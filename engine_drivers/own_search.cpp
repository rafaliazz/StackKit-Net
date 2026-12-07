// Derived from StackRabbit (c) Gregory Cannon, ISC licence.
// https://github.com/GregoryCannon/StackRabbit
//
// Permission to use, copy, modify, and/or distribute this software for any purpose with or
// without fee is hereby granted, provided that the above copyright notice and this permission
// notice appear in all copies.
//
// THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
// SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE
// AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
// WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
// NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
// PERFORMANCE OF THIS SOFTWARE.
//
// own_search.cpp: the playouts of StackKit-Net's own search (stackkit_net/own_search.py). The
// engine supplies only the rules: legal placements (fastMoveSearch, tap mode), line clears and
// levels (advanceGameState). The caller supplies the pairs to search (from its policy network)
// and the piece sequences (its own sampler); playout moves are chosen by a learned rollout
// policy loaded from a weights file; the final board of every playout is emitted as a leaf for
// the caller's value network, in hybrid_lookup's record format.
//
// Rollout (A), linear: score = W[band] . D-T features (stackkit_net.data.pack.dt_features, same
// definitions) + W[band][9 + lines cleared], band = 0 below level 19, 1 for 19-28, 2 from 29;
// the playout plays the argmax (first wins a tie). Weights file: "own-rollout linear 1" then
// 3 x 14 floats.
// Rollout (B), nnue: b2 + w2 . relu(b1 + W1 [200 afterstate cells, lines cleared one-hot, band
// one-hot]). Weights file: "own-rollout nnue 1", hidden size H, then 208 rows of H (W1), b1, w2,
// b2 (stackkit_net.own_search.export_nnue).
// Rollout (B) v2, nnue: sparse inputs (cells, column heights and holes one-hot, cleared, band,
// next piece of the sequence) -> accumulator H -> H2 -> 1; header "own-rollout nnue 2", then
// "H H2 505" and the weights (export_nnue2). Accumulators are updated incrementally per
// placement without a line clear.
//
// A playout runs its full length (leaf) or until a piece has no legal placement (StackRabbit's
// deathCoef of the root mode). Rewards are getLineClearFactor with the root weights, as in the
// hybrid: the rating scale the value head was trained on. Pair reward = first + second clear.
//
// Test switches (sanity golden against hybrid_lookup): PAIRS = "sr" takes StackRabbit's
// shortlist (searchDepth2, sorted, repeat cap, breadth); ROLLOUT = "sr" plays pickLockPlacement
// and leaves also carry StackRabbit's fastEval ("fe"); SEQS = "canonical" uses the canonical
// batches. Unlike hybrid_lookup there is no killscreen early evaluation and no perfect-play mode.
//
// Usage: own_search [WEIGHTS]   (WEIGHTS needed for ROLLOUT = "w")
// Reads one line per request: the 11 fields of label_batch's pipe string
//   board|level|lines|cur|next|timeline|playouts|length|breadth|aggression|-1|
// followed by PAIRS|ROLLOUT|SEQS|, where
//   PAIRS   = "r,x,y,r,x,y;..." (first and second placement per pair) or "sr"
//   ROLLOUT = "w" (weights file), "wlog" (the same, and "states": level, lines, piece, next
//             piece and 20 rows of every state the rollout faced in the first 8 playouts of each
//             pair, for DAgger), or "sr"
//   SEQS    = playouts x (length + 1) piece digits, row-major (the last piece of a row is the
//             leaf's next piece), or "canonical"
// Writes one JSON line: hybrid_lookup's fields ("order", "pairs", "n", "s", "reward", "fe",
// "meta", "rows") plus "second" (second keys per pair), "scored" (placements scored by the
// rollout policy), "playout_ms" and "ms". On a bad line: {"error":"..."}.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src own_search.cpp -o own_search

#include "backend/main.cpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#pragma GCC optimize("O3") // vectorize the accumulator and dense loops below (not the engine)

enum Kind { NONE_KIND, LINEAR, NNUE };
static Kind kind = NONE_KIND;
static bool haveWeights = false;
static float W[3][14]; // linear
// nnue: sparse 0/1 inputs -> accumulator of H (ReLU) -> H2 (ReLU, if H2 > 0) -> 1.
// v1 inputs: 200 cells (row-major, row 0 = top), cleared (5), band (3).
// v2 inputs: 200 cells, column height one-hot (10 x 21), column holes one-hot (10 x 8, capped
// at 7), cleared (5), band (3), next piece of the sequence (7) (stackkit_net.own_search).
static int nnueVersion = 0, H = 0, H2 = 0;
static int inCleared = 200, inBand = 205, inNext = -1;
static const int IN_HEIGHT = 200, IN_HOLES = 410;
static std::vector<float> N1, B1, W2T, B2V, WO; // [IN][H], [H], [H][H2], [H2], [H2 or H]
// The first layer runs in int16 (16 lanes per AVX2 instruction): weights and bias times a power of
// two QS, rounded; QS is the largest power of two that keeps every unit's worst case (bias + its
// 260 largest weights) inside int16, so the accumulator never overflows.
// stackkit_net.own_search.quantize_first_layer reproduces it exactly.
static std::vector<int16_t> Q1, QB1;
static float QINV = 1;
// v3 (stackkit_net.own_search, owner-approved board descriptions): v2's cells, heights and holes,
// plus neighbour height differences (9 x 17), well depth (10 x 9) and the placement's 9 D-T
// features bucketed (width, count per feature), then cleared, band, next piece.
static const int V3_DIFF = 490, V3_WELL = 643, V3_DT = 733;
static const int DT_WIDTH[9] = {1, 1, 2, 2, 1, 1, 2, 1, 1};
static const int DT_COUNT[9] = {20, 17, 40, 40, 40, 40, 40, 20, 21};
static const int V3_CLEARED = V3_DT + 278, V3_IN = V3_CLEARED + 15;
static float BO = 0;

static bool readFloats(std::ifstream &f, std::vector<float> &v, size_t n) {
  v.resize(n);
  for (float &x : v)
    if (!(f >> x))
      return false;
  return true;
}

static bool loadWeights(const char *path) {
  std::ifstream f(path);
  std::string a, b;
  int version = 0;
  if (!(f >> a >> b >> version) || a != "own-rollout")
    return false;
  if (b == "linear" && version == 1) {
    kind = LINEAR;
    for (auto &band : W)
      for (float &w : band)
        if (!(f >> w))
          return false;
    return true;
  }
  if (b != "nnue" || version < 1 || version > 3)
    return false;
  kind = NNUE;
  nnueVersion = version;
  int inputs = 208;
  if (version == 1) {
    if (!(f >> H) || H <= 0 || H > 4096)
      return false;
  } else {
    const int want = version == 2 ? 505 : V3_IN;
    if (!(f >> H >> H2 >> inputs) || H <= 0 || H > 4096 || H2 < 0 || H2 > 256 || inputs != want)
      return false;
    if (version == 2)
      inCleared = 490, inBand = 495, inNext = 498;
    else
      inCleared = V3_CLEARED, inBand = V3_CLEARED + 5, inNext = V3_CLEARED + 8;
  }
  if (!readFloats(f, N1, (size_t)inputs * H) || !readFloats(f, B1, H))
    return false;
  { // int16 first layer
    const int K = std::min(inputs, 260);
    double worst = 0;
    std::vector<double> col(inputs);
    for (int j = 0; j < H; j++) {
      for (int i = 0; i < inputs; i++)
        col[i] = std::fabs((double)N1[(size_t)i * H + j]);
      std::partial_sort(col.begin(), col.begin() + K, col.end(), std::greater<double>());
      double b = std::fabs((double)B1[j]);
      for (int i = 0; i < K; i++)
        b += col[i];
      worst = std::max(worst, b);
    }
    double qs = 1;
    while (qs < 4096 && qs * 2 * worst <= 32000)
      qs *= 2;
    QINV = (float)(1 / qs);
    Q1.resize(N1.size());
    QB1.resize(H);
    for (size_t i = 0; i < N1.size(); i++)
      Q1[i] = (int16_t)std::floor((double)N1[i] * qs + 0.5);
    for (int j = 0; j < H; j++)
      QB1[j] = (int16_t)std::floor((double)B1[j] * qs + 0.5);
  }
  if (H2) { // file: W2 as H2 lines of H; stored transposed for the axpy loop
    std::vector<float> w2;
    if (!readFloats(f, w2, (size_t)H2 * H) || !readFloats(f, B2V, H2))
      return false;
    W2T.resize((size_t)H * H2);
    for (int j = 0; j < H2; j++)
      for (int i = 0; i < H; i++)
        W2T[(size_t)i * H2 + j] = w2[(size_t)j * H + i];
  }
  return readFloats(f, WO, H2 ? H2 : H) && (f >> BO);
}

// Accumulator row updates (int16), also compiled for AVX2 and picked at runtime.
using Acc = int16_t;
static void addRowSse(Acc *__restrict h, const Acc *__restrict row, int n) {
  for (int j = 0; j < n; j++)
    h[j] += row[j];
}
__attribute__((target("avx2"))) static void addRowAvx(Acc *__restrict h, const Acc *__restrict row,
                                                      int n) {
  for (int j = 0; j < n; j++)
    h[j] += row[j];
}
static void subRowSse(Acc *__restrict h, const Acc *__restrict row, int n) {
  for (int j = 0; j < n; j++)
    h[j] -= row[j];
}
__attribute__((target("avx2"))) static void subRowAvx(Acc *__restrict h, const Acc *__restrict row,
                                                      int n) {
  for (int j = 0; j < n; j++)
    h[j] -= row[j];
}
static const bool AVX2 = __builtin_cpu_supports("avx2");

static void addRow(Acc *h, int input) {
  (AVX2 ? addRowAvx : addRowSse)(h, &Q1[(size_t)input * H], H);
}

static void subRow(Acc *h, int input) {
  (AVX2 ? subRowAvx : subRowSse)(h, &Q1[(size_t)input * H], H);
}

static void addCells(Acc *h, int r, unsigned x) { // the filled cells of row r
  for (; x; x &= x - 1)
    addRow(h, r * 10 + 9 - __builtin_ctz(x));
}

// Per-column height and filled-cell count of a board (holes = height - filled).
static void columnStats(const unsigned board[20], int height[10], int filled[10]) {
  for (int c = 0; c < 10; c++)
    height[c] = filled[c] = 0;
  for (int r = 0; r < 20; r++)
    for (unsigned x = board[r]; x; x &= x - 1) {
      const int c = 9 - __builtin_ctz(x);
      filled[c]++;
      if (!height[c])
        height[c] = 20 - r;
    }
}

static int heightInput(int c, int h) { return IN_HEIGHT + c * 21 + h; }
static int holesInput(int c, int h, int f) { return IN_HOLES + c * 8 + std::min(h - f, 7); }

// Accumulator of a whole board (everything but lines cleared).
static void nnueBase(const unsigned board[20], int band, int next, Acc *h) {
  for (int j = 0; j < H; j++)
    h[j] = QB1[j];
  addRow(h, inBand + band);
  if (inNext >= 0 && next >= 0)
    addRow(h, inNext + next);
  for (int r = 0; r < 20; r++)
    addCells(h, r, board[r]);
  if (nnueVersion == 2) {
    int height[10], filled[10];
    columnStats(board, height, filled);
    for (int c = 0; c < 10; c++) {
      addRow(h, heightInput(c, height[c]));
      addRow(h, holesInput(c, height[c], filled[c]));
    }
  }
}

// Middle layer z += sum over active units i of relu(h[i]) * W2T[i] (one call per placement).
static void middleSse(float *__restrict z, const Acc *__restrict h, const float *__restrict w2t,
                      int n, int m) {
  for (int i = 0; i < n; i++) {
    const float a = h[i] * QINV;
    if (a <= 0)
      continue;
    const float *w = w2t + (size_t)i * m;
    for (int k = 0; k < m; k++)
      z[k] += a * w[k];
  }
}
__attribute__((target("avx2"))) static void middleAvx(float *__restrict z,
                                                      const Acc *__restrict h,
                                                      const float *__restrict w2t, int n, int m) {
  for (int i = 0; i < n; i++) {
    const float a = h[i] * QINV;
    if (a <= 0)
      continue;
    const float *w = w2t + (size_t)i * m;
    for (int k = 0; k < m; k++)
      z[k] += a * w[k];
  }
}

static float nnueOut(const Acc *h, float *z) {
  float s = BO;
  if (!H2) {
    for (int j = 0; j < H; j++)
      s += (h[j] > 0 ? h[j] * QINV : 0) * WO[j];
    return s;
  }
  for (int k = 0; k < H2; k++)
    z[k] = B2V[k];
  (AVX2 ? middleAvx : middleSse)(z, h, W2T.data(), H, H2);
  for (int k = 0; k < H2; k++)
    s += (z[k] > 0 ? z[k] : 0) * WO[k];
  return s;
}
static int popcount(unsigned x) { return __builtin_popcount(x); }

// D-T features (pack.DT_NAMES order) of one placement: rows before, rows after clear, piece rows
// from y; all 10-bit rows (bit 9 = column 0, row 0 = top).
static void dtFeatures(const unsigned before[20], const unsigned after[20], const unsigned piece[4],
                       int y, float out[9]) {
  double cells = 0, weighted = 0;
  int full = 0, fullCells = 0;
  for (int k = 0; k < 4; k++) {
    int r = y + k;
    if (r < 0 || r >= 20)
      continue;
    int pc = popcount(piece[k]);
    cells += pc;
    weighted += (double)pc * r;
    if (((before[r] | piece[k]) & FULL_ROW) == FULL_ROW) {
      full++;
      fullCells += pc;
    }
  }
  int top = 0;
  while (top < 20 && !after[top])
    top++;
  // Rows above top - 1 are empty with an empty row below: 2 row transitions each, nothing else.
  const int r0 = top > 0 ? top - 1 : 0;
  int rowTr = 2 * r0, colTr = 0, holes = 0, wells = 0, holeDepth = 0, holeRows = 0;
  // Per-column counters as 5 bit planes (values up to 20): filled cells above, well run depth.
  unsigned above[5] = {}, run[5] = {};
  unsigned cover = 0;
  for (int r = r0; r < 20; r++) {
    const unsigned x = after[r];
    const unsigned pad = (1u << 11) | (x << 1) | 1u;
    rowTr += popcount((pad ^ (pad >> 1)) & 0x7FFu);
    colTr += popcount(x ^ (r < 19 ? after[r + 1] : FULL_ROW));
    const unsigned hole = ~x & cover & FULL_ROW;
    if (hole) {
      holes += popcount(hole);
      holeRows++;
      for (int k = 0; k < 5; k++)
        holeDepth += popcount(hole & above[k]) << k;
    }
    for (unsigned k = 0, carry = x; k < 5 && carry; k++) { // above += x
      const unsigned t = above[k] & carry;
      above[k] ^= carry;
      carry = t;
    }
    const unsigned well = ~x & ((x >> 1) | (1u << 9)) & (((x << 1) & FULL_ROW) | 1u);
    for (unsigned k = 0, carry = FULL_ROW; k < 5; k++) { // run = well ? run + 1 : 0
      const unsigned t = run[k] & carry;
      run[k] = (run[k] ^ carry) & well;
      carry = t;
    }
    if (well)
      for (int k = 0; k < 5; k++)
        wells += popcount(run[k]) << k;
    cover |= x;
  }
  const int height = 20 - top;
  out[0] = (float)(20 - weighted / (cells > 0 ? cells : 1));
  out[1] = (float)(full * fullCells);
  out[2] = (float)rowTr;
  out[3] = (float)colTr;
  out[4] = (float)holes;
  out[5] = (float)wells;
  out[6] = (float)holeDepth;
  out[7] = (float)holeRows;
  out[8] = (float)height;
}

static void rows20(const unsigned int *board, unsigned out[20]) {
  for (int r = 0; r < 20; r++)
    out[r] = board[r] & FULL_ROW;
}

static void pieceRows(const Piece *piece, const LockPlacement &p, unsigned out[4]) {
  for (int k = 0; k < 4; k++)
    out[k] = SHIFTBY(piece->rowsByRotation[p.rotationIndex][k], p.x) & FULL_ROW;
}

// v3 column descriptions: 10 heights, 10 hole counts, 9 neighbour differences, 10 well depths
// (input indices, from per-column height and filled-cell counts).
static const int N_DESC = 39;
static void descIdx(const int height[10], const int filled[10], int out[N_DESC]) {
  for (int c = 0; c < 10; c++) {
    out[c] = heightInput(c, height[c]);
    out[10 + c] = holesInput(c, height[c], filled[c]);
    const int l = c ? height[c - 1] : 20, r = c < 9 ? height[c + 1] : 20;
    out[29 + c] = V3_WELL + c * 9 + std::max(0, std::min(std::min(l, r) - height[c], 8));
    if (c < 9)
      out[20 + c] = V3_DIFF + c * 17 + 8 + std::max(-8, std::min(height[c + 1] - height[c], 8));
  }
}

// v3 placement descriptions: the 9 D-T features of the placement, bucketed.
static void addDtRows(Acc *h, const unsigned before[20], const unsigned after[20],
                      const unsigned piece4[4], int y) {
  float f[9];
  dtFeatures(before, after, piece4, y, f);
  for (int k = 0, off = V3_DT; k < 9; off += DT_COUNT[k], k++) {
    const int b = (int)std::floor(f[k] / DT_WIDTH[k]);
    addRow(h, off + std::max(0, std::min(b, DT_COUNT[k] - 1)));
  }
}

// The learned rollout's argmax over the placements (linear or nnue, from the weights file);
// `next` is the piece after this one in the sequence (an nnue v2 input).
static LockPlacement pickLearned(const GameState &state, const Piece *piece, int next,
                                 const std::vector<LockPlacement> &placements, long long &scored) {
  const int band = (state.level >= 19) + (state.level >= 29);
  const float *w = W[band];
  std::vector<Acc> h(H), base(H);
  std::vector<float> z(H2);
  unsigned before[20], after[20], piece4[4];
  unsigned int board[20];
  int height[10], filled[10];
  rows20(state.board, before);
  int parentDesc[N_DESC], desc[N_DESC];
  if (kind == NNUE) {
    nnueBase(before, band, next, base.data());
    columnStats(before, height, filled);
    if (nnueVersion == 3) { // the parent's column descriptions, swapped per placement below
      descIdx(height, filled, parentDesc);
      for (int k : parentDesc)
        addRow(base.data(), k);
    }
  }
  float best = 0;
  size_t bestI = 0;
  for (size_t i = 0; i < placements.size(); i++) {
    const int cleared = getNewBoardAndLinesCleared(state.board, placements[i], board);
    float s;
    if (kind == NNUE) {
      if (cleared) { // rows moved: from scratch
        rows20(board, after);
        nnueBase(after, band, next, h.data());
        if (nnueVersion == 3) {
          int ah[10], af[10];
          columnStats(after, ah, af);
          descIdx(ah, af, desc);
          for (int k : desc)
            addRow(h.data(), k);
        }
      } else { // parent + the piece's cells (+ its columns' new height and holes)
        h = base;
        const int y = placements[i].y;
        pieceRows(piece, placements[i], piece4);
        unsigned cols = 0;
        for (int k = 0; k < 4; k++)
          if (y + k >= 0 && y + k < 20) {
            addCells(h.data(), y + k, piece4[k]);
            cols |= piece4[k];
          }
        if (nnueVersion == 3) { // new heights and fills of the touched columns
          int nh[10], nf[10];
          std::copy(height, height + 10, nh);
          std::copy(filled, filled + 10, nf);
          for (int k = 0; k < 4; k++)
            for (unsigned x = (y + k >= 0 && y + k < 20) ? piece4[k] : 0; x; x &= x - 1) {
              const int c = 9 - __builtin_ctz(x);
              nf[c]++;
              nh[c] = std::max(nh[c], 20 - (y + k));
            }
          descIdx(nh, nf, desc);
          for (int k = 0; k < N_DESC; k++)
            if (desc[k] != parentDesc[k]) {
              subRow(h.data(), parentDesc[k]);
              addRow(h.data(), desc[k]);
            }
        }
        if (nnueVersion == 2)
          for (unsigned x = cols; x; x &= x - 1) {
            const int c = 9 - __builtin_ctz(x), bit = 1 << (9 - c);
            int nh = height[c], nf = filled[c];
            for (int k = 3; k >= 0; k--)
              if (y + k >= 0 && y + k < 20 && (piece4[k] & bit)) {
                nf++;
                nh = std::max(nh, 20 - (y + k));
              }
            if (nh != height[c]) {
              subRow(h.data(), heightInput(c, height[c]));
              addRow(h.data(), heightInput(c, nh));
            }
            const int was = holesInput(c, height[c], filled[c]), now = holesInput(c, nh, nf);
            if (now != was) {
              subRow(h.data(), was);
              addRow(h.data(), now);
            }
          }
      }
      if (nnueVersion == 3) {
        rows20(board, after);
        pieceRows(piece, placements[i], piece4);
        addDtRows(h.data(), before, after, piece4, placements[i].y);
      }
      addRow(h.data(), inCleared + cleared);
      s = nnueOut(h.data(), z.data());
    } else {
      rows20(board, after);
      pieceRows(piece, placements[i], piece4);
      float f[9];
      dtFeatures(before, after, piece4, placements[i].y, f);
      s = w[9 + cleared];
      for (int k = 0; k < 9; k++)
        s += w[k] * f[k];
    }
    if (i == 0 || s > best) {
      best = s;
      bestI = i;
    }
  }
  scored += (long long)placements.size();
  return placements[bestI];
}

struct Out {
  std::string s, reward, fe, meta, rows, states;
  long long scored = 0;
  double playoutMs = 0;
};

static void num(std::string &dst, float v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%.9g,", v);
  dst += buf;
}

static void ints(std::string &dst, std::initializer_list<int> vs) {
  for (int v : vs)
    dst += std::to_string(v) + ",";
}

struct Search {
  PieceRangeContext ranges[4];
  EvalContext root;
  AggressionLevel aggression;
  bool srRollout;
  bool logStates; // rollout "wlog": also emit the states the rollout visits (DAgger)
};

static const int LOGGED_PLAYOUTS = 8; // per pair, with "wlog"

static int rangeIndex(int level) { return isGravityDoubled(level) ? 0 : getGravity(level); }

// One playout from `state` (after the pair) along `seq`; appends its fixed score or a leaf.
static void playout(GameState state, const Search &S, const int *seq, int length, int nextPiece,
                    Out &out, bool logStates = false) {
  float totalReward = 0;
  std::vector<LockPlacement> placements;
  for (int i = 0; i < length; i++) {
    EvalContext stepContext;
    const EvalContext *ctx = &S.root;
    const char *timeline = S.ranges[rangeIndex(state.level)].inputFrameTimeline;
    if (S.srRollout) { // as hybrid_lookup's leafSequence
      stepContext = getEvalContext(state, S.ranges, false, S.aggression);
      ctx = &stepContext;
      timeline = ctx->pieceRangeContext.inputFrameTimeline;
    }
    const Piece *piece = &PIECE_LIST[seq[i]];
    if (logStates) { // level, lines, piece, next piece, 20 rows: a position the rollout faced
      ints(out.states, {state.level, state.lines, seq[i], i + 1 < length ? seq[i + 1] : nextPiece});
      for (int r = 0; r < 20; r++)
        ints(out.states, {(int)(state.board[r] & FULL_ROW)});
    }
    placements.clear();
    fastMoveSearch(state, piece, timeline, placements);
    if (placements.empty()) {
      num(out.s, ctx->weights.deathCoef);
      return;
    }
    LockPlacement best;
    if (S.srRollout) {
      best = pickLockPlacement(state, ctx, placements);
      out.scored += (long long)placements.size();
    } else {
      const int after = i + 1 < length ? seq[i + 1] : nextPiece;
      best = pickLearned(state, piece, after, placements, out.scored);
    }
    GameState next = advanceGameState(state, best, ctx);
    if (i == length - 1) {
      if (S.srRollout) {
        EvalContext contextRaw = *ctx;
        if (contextRaw.aiMode != S.root.aiMode) {
          contextRaw.aiMode = S.root.aiMode;
          contextRaw.weights = getWeights(S.root.aiMode, false, S.aggression);
          contextRaw.shouldRewardLineClears = (S.root.aiMode == LINEOUT);
          next = advanceGameState(state, best, &contextRaw);
        }
        num(out.fe, fastEval(state, next, best, &contextRaw));
      }
      out.s += "null,";
      num(out.reward, totalReward);
      ints(out.meta, {state.level, state.lines, nextPiece, next.lines - state.lines, best.y});
      for (int r = 0; r < 20; r++)
        ints(out.rows, {(int)(state.board[r] & FULL_ROW)});
      for (int r = 0; r < 20; r++)
        ints(out.rows, {(int)(next.board[r] & FULL_ROW)});
      unsigned p4[4];
      pieceRows(piece, best, p4);
      for (unsigned p : p4)
        ints(out.rows, {(int)p});
      return;
    }
    totalReward += getLineClearFactor(next.lines - state.lines, S.root.weights,
                                      S.root.shouldRewardLineClears, state.lines,
                                      S.root.lineoutAt29);
    state = next;
  }
}

static std::string jsonList(std::string s) {
  if (!s.empty())
    s.pop_back();
  return "[" + s + "]";
}

static bool findPlacement(const GameState &state, const Piece *piece, const char *timeline,
                          int rot, int x, int y, LockPlacement &found) {
  std::vector<LockPlacement> placements;
  fastMoveSearch(state, piece, timeline, placements);
  for (const LockPlacement &p : placements)
    if (p.rotationIndex == rot && p.x == x && p.y == y) {
      found = p;
      return true;
    }
  return false;
}

static std::string key(int rot, int x, int y) {
  return std::to_string(rot) + "|" + std::to_string(x) + "|" + std::to_string(y);
}

struct Pair {
  std::string first, second;
  float reward;
  bool played;
  GameState state;
};

static std::string run(const std::string &line) {
  std::vector<std::string> f;
  std::stringstream ss(line.size() > 201 ? line.substr(201) : "");
  for (std::string x; std::getline(ss, x, '|');)
    f.push_back(x);
  bool ok = line.size() > 201 && line[200] == '|' && f.size() == 13
            && line.find_first_not_of("01") == 200 && f[2].size() == 1 && f[3].size() == 1
            && f[2][0] >= '0' && f[2][0] <= '6' && f[3][0] >= '0' && f[3][0] <= '6'
            && !f[4].empty() && f[4].find_first_not_of("X.") == std::string::npos
            && f[9] == "-1" && (f[11] == "w" || f[11] == "wlog" || f[11] == "sr");
  if (!ok)
    return "{\"error\":\"expected board|level|lines|cur|next|timeline|playouts|length|breadth|"
           "aggression|-1|PAIRS|w or sr|SEQS|\"}";
  if (f[11] != "sr" && !haveWeights)
    return "{\"error\":\"rollout w needs a weights file argument\"}";
  const int level = std::stoi(f[0]), lines = std::stoi(f[1]);
  const int playoutCount = std::stoi(f[5]), length = std::stoi(f[6]), breadth = std::stoi(f[7]);
  Search S;
  S.aggression = f[8] == "safe"    ? SAFE
                 : f[8] == "aggro" ? AGGRO
                 : f[8] == "hyper" ? HYPER
                                   : (AggressionLevel)-1;
  S.srRollout = f[11] == "sr";
  S.logStates = f[11] == "wlog";
  if (S.aggression == (AggressionLevel)-1 || playoutCount <= 0 || breadth <= 0 || length <= 0
      || length >= SEQUENCE_LENGTH)
    return "{\"error\":\"needs playouts, 0 < length < " + std::to_string(SEQUENCE_LENGTH)
           + ", breadth > 0 and safe/aggro/hyper\"}";
  const Piece *cur = &PIECE_LIST[f[2][0] - '0'], *next = &PIECE_LIST[f[3][0] - '0'];

  // State and contexts as mainProcess sets them up (tap mode).
  GameState state = {{}, {}, 0, 0, lines, level};
  encodeBoard(line.c_str(), state.board);
  getSurfaceArray(state.board, state.surfaceArray);
  std::pair<int, float> holes = updateSurfaceAndHoles(state.surfaceArray, state.board, 9, false);
  state.numTrueHoles = holes.first;
  state.numPartialHoles = holes.second;
  const char *tl = f[4].c_str();
  S.ranges[0] = getPieceRangeContext(tl, 1, true);
  S.ranges[1] = getPieceRangeContext(tl, 1, false);
  S.ranges[2] = getPieceRangeContext(tl, 2, false);
  S.ranges[3] = getPieceRangeContext(tl, 3, false);
  S.root = getEvalContext(state, S.ranges, false, S.aggression);
  holes = updateSurfaceAndHoles(state.surfaceArray, state.board,
                                S.root.countWellHoles ? -1 : S.root.wellColumn,
                                S.root.aiMode == DIG);
  state.numTrueHoles = holes.first;
  state.numPartialHoles = holes.second;
  const char *rootTimeline = S.root.pieceRangeContext.inputFrameTimeline;

  // Pairs.
  std::vector<Pair> pairs;
  std::vector<std::string> order;
  if (f[10] == "sr") { // StackRabbit's shortlist, as hybrid_lookup
    std::vector<Possibility> possibilities;
    searchDepth2(state, cur, next, -1, -1, rootTimeline, &S.root, possibilities);
    std::unordered_map<std::string, float> lockValueMap; // its iteration order is "order"
    std::unordered_map<std::string, int> repeats;
    int played = 0;
    for (const Possibility *p : sortPossibilitiesDesc(possibilities)) {
      const std::string k = encodeLockPosition(p->firstPlacement);
      const bool play = played < breadth && repeats[k] < LOCK_POSITION_REPEAT_CAP;
      repeats[k] += 1;
      if (lockValueMap.count(k) == 0)
        lockValueMap[k] = 0;
      played += play;
      pairs.push_back({k, encodeLockPosition(p->secondPlacement),
                       play ? p->immediateReward : S.root.weights.deathCoef, play,
                       p->resultingState});
    }
    for (const auto &kv : lockValueMap)
      order.push_back(kv.first);
  } else {
    std::stringstream ps(f[10]);
    for (std::string item; std::getline(ps, item, ';');) {
      int v[6];
      if (sscanf(item.c_str(), "%d,%d,%d,%d,%d,%d", v, v + 1, v + 2, v + 3, v + 4, v + 5) != 6)
        return "{\"error\":\"bad pair " + item + "\"}";
      LockPlacement p1, p2;
      if (!findPlacement(state, cur, rootTimeline, v[0], v[1], v[2], p1))
        return "{\"error\":\"illegal first placement " + item + "\"}";
      const GameState s1 = advanceGameState(state, p1, &S.root);
      if (!findPlacement(s1, next, rootTimeline, v[3], v[4], v[5], p2))
        return "{\"error\":\"illegal second placement " + item + "\"}";
      const GameState s2 = advanceGameState(s1, p2, &S.root);
      const float reward =
          getLineClearFactor(s1.lines - state.lines, S.root.weights,
                             S.root.shouldRewardLineClears, state.lines, S.root.lineoutAt29)
          + getLineClearFactor(s2.lines - s1.lines, S.root.weights,
                               S.root.shouldRewardLineClears, s1.lines, S.root.lineoutAt29);
      const std::string k = key(v[0], v[1], v[2]);
      if (std::find(order.begin(), order.end(), k) == order.end())
        order.push_back(k);
      pairs.push_back({k, key(v[3], v[4], v[5]), reward, true, s2});
    }
  }

  // Sequences.
  const int *sequences;
  int n, stride;
  std::vector<int> given;
  if (f[12] == "canonical") { // getPlayoutScore's choice, as hybrid_lookup
    n = std::min(playoutCount, CANONICAL_SEQUENCE_BATCH_SIZE);
    const bool exhaustive = (n == 7 && length == 1) || (n == 49 && length == 2)
                            || (n == 343 && length == 3) || (n == 2401 && length == 4);
    stride = exhaustive ? EXHAUSTIVE_SEQUENCE_LENGTH : SEQUENCE_LENGTH;
    sequences =
        exhaustive ? exhaustivePieceSequences : canonicalPieceSequencesForLastPiece[next->index];
  } else {
    n = playoutCount;
    stride = length + 1;
    if ((long long)f[12].size() != (long long)n * stride
        || f[12].find_first_not_of("0123456") != std::string::npos)
      return "{\"error\":\"SEQS must be playouts x (length + 1) digits 0-6\"}";
    for (char c : f[12])
      given.push_back(c - '0');
    sequences = given.data();
  }

  Out out;
  std::string pairJson, secondJson;
  const auto t0 = std::chrono::steady_clock::now();
  for (const Pair &p : pairs) {
    pairJson += "[\"" + p.first + "\",";
    num(pairJson, p.reward);
    pairJson += p.played ? "1]," : "0],";
    secondJson += "\"" + p.second + "\",";
    if (!p.played)
      continue;
    for (int i = 0; i < n; i++) {
      const int *seq = sequences + i * stride;
      playout(p.state, S, seq, length, length < stride ? seq[length] : -1, out,
              S.logStates && i < LOGGED_PLAYOUTS);
    }
  }
  out.playoutMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::string orderJson;
  for (const std::string &k : order)
    orderJson += "\"" + k + "\",";
  char tail[96];
  snprintf(tail, sizeof(tail), ",\"scored\":%lld,\"playout_ms\":%.3f", out.scored, out.playoutMs);
  return "{\"order\":" + jsonList(orderJson) + ",\"pairs\":" + jsonList(pairJson)
         + ",\"second\":" + jsonList(secondJson) + ",\"n\":" + std::to_string(n)
         + ",\"s\":" + jsonList(out.s) + ",\"reward\":" + jsonList(out.reward)
         + ",\"fe\":" + jsonList(out.fe) + ",\"meta\":" + jsonList(out.meta)
         + ",\"rows\":" + jsonList(out.rows) + ",\"states\":" + jsonList(out.states) + tail;
}

int main(int argc, char **argv) {
  if (argc > 1 && !(haveWeights = loadWeights(argv[1]))) {
    std::cerr << "own_search: cannot read linear rollout weights from " << argv[1] << std::endl;
    return 2;
  }
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    auto t0 = std::chrono::steady_clock::now();
    std::string result = run(line);
    if (result.rfind("{\"error\"", 0) != 0) {
      char ms[48];
      snprintf(ms, sizeof(ms), ",\"ms\":%.3f}",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count());
      result += ms;
    }
    std::cout << result << std::endl;
  }
  return 0;
}
