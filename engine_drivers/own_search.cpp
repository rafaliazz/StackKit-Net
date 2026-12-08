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
//   PAIRS   = "policy" (this driver lists the legal pairs, the caller picks: policyPairs),
//             "r,x,y,r,x,y;..." (explicit first and second placement per pair) or "sr"
//   ROLLOUT = "w" (weights file), "wlog" (the same, and "states": level, lines, piece, next
//             piece and 20 rows of every state the rollout faced in the first 8 playouts of each
//             pair, for DAgger), "sr", "gpu" (every step's candidates go to the caller, which
//             answers with its choices: chooseGpu; no weights file needed) or "gpucheck" (the
//             same, plus this driver's own scores of every candidate, for the parity test)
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
#include <cstdint>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif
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

// Middle and output layers in double, so the GPU scorer (float64 there too) gets the same
// numbers up to the last bits: z += sum over active units i of relu(h[i]) * W2T[i].
static void middleSse(double *__restrict z, const Acc *__restrict h, const float *__restrict w2t,
                      int n, int m) {
  for (int i = 0; i < n; i++) {
    if (h[i] <= 0)
      continue;
    const double a = h[i] * (double)QINV;
    const float *w = w2t + (size_t)i * m;
    for (int k = 0; k < m; k++)
      z[k] += a * w[k];
  }
}
__attribute__((target("avx2"))) static void middleAvx(double *__restrict z,
                                                      const Acc *__restrict h,
                                                      const float *__restrict w2t, int n, int m) {
  for (int i = 0; i < n; i++) {
    if (h[i] <= 0)
      continue;
    const double a = h[i] * (double)QINV;
    const float *w = w2t + (size_t)i * m;
    for (int k = 0; k < m; k++)
      z[k] += a * w[k];
  }
}

static double nnueOut(const Acc *h, double *z) {
  double s = BO;
  if (!H2) {
    for (int j = 0; j < H; j++)
      s += (h[j] > 0 ? h[j] * (double)QINV : 0) * WO[j];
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

// v3 placement descriptions: input indices of the 9 D-T features of the placement, bucketed.
static void dtIdx(const unsigned before[20], const unsigned after[20], const unsigned piece4[4],
                  int y, int out[9]) {
  float f[9];
  dtFeatures(before, after, piece4, y, f);
  for (int k = 0, off = V3_DT; k < 9; off += DT_COUNT[k], k++) {
    const int b = (int)std::floor(f[k] / DT_WIDTH[k]);
    out[k] = off + std::max(0, std::min(b, DT_COUNT[k] - 1));
  }
}

static void addDtRows(Acc *h, const unsigned before[20], const unsigned after[20],
                      const unsigned piece4[4], int y) {
  int idx[9];
  dtIdx(before, after, piece4, y, idx);
  for (int k : idx)
    addRow(h, k);
}

// GPU rollout inputs (v3) of every placement of `piece` on `state`: the 200 afterstate cells packed
// as numpy.packbits does (row-major, row 0 = top), and the 51 active non-cell input indices in
// stackkit_net.own_search.nnue3_extras order (heights, holes, differences, wells, D-T buckets,
// cleared, band, next).
static const int V3_EXTRAS = N_DESC + 9 + 3;

// The 200 cells of 20 rows packed as numpy.packbits does (row-major, row 0 = top), appended.
static void packCells(const unsigned rows[20], std::vector<uint8_t> &bits) {
  uint8_t packed[25];
  uint32_t acc = 0; // the 200 cells as one bit stream, 10 per row, most significant first
  for (int r = 0, have = 0, o = 0; r < 20; r++) {
    acc = (acc << 10) | (rows[r] & FULL_ROW);
    for (have += 10; have >= 8; have -= 8)
      packed[o++] = (uint8_t)(acc >> (have - 8));
  }
  bits.insert(bits.end(), packed, packed + 25);
}
static void v3Inputs(const GameState &state, const Piece *piece, int next,
                     const std::vector<LockPlacement> &placements, std::vector<uint8_t> &bits,
                     std::vector<int16_t> &idx) {
  const int band = (state.level >= 19) + (state.level >= 29);
  unsigned before[20], after[20], piece4[4];
  unsigned int board[20];
  int height[10], filled[10], nh[10], nf[10], desc[N_DESC], dt[9];
  rows20(state.board, before);
  columnStats(before, height, filled);
  for (const LockPlacement &p : placements) {
    const int cleared = getNewBoardAndLinesCleared(state.board, p, board);
    rows20(board, after);
    pieceRows(piece, p, piece4);
    if (cleared) {
      columnStats(after, nh, nf);
    } else { // the parent's column stats plus the piece's cells
      std::copy(height, height + 10, nh);
      std::copy(filled, filled + 10, nf);
      for (int k = 0; k < 4; k++)
        for (unsigned x = (p.y + k >= 0 && p.y + k < 20) ? piece4[k] : 0; x; x &= x - 1) {
          const int c = 9 - __builtin_ctz(x);
          nf[c]++;
          nh[c] = std::max(nh[c], 20 - (p.y + k));
        }
    }
    descIdx(nh, nf, desc);
    dtIdx(before, after, piece4, p.y, dt);
    packCells(after, bits);
    for (int k : desc)
      idx.push_back((int16_t)k);
    for (int k : dt)
      idx.push_back((int16_t)k);
    idx.push_back((int16_t)(V3_CLEARED + cleared));
    idx.push_back((int16_t)(V3_CLEARED + 5 + band));
    idx.push_back((int16_t)(V3_CLEARED + 8 + std::max(next, 0)));
  }
}

// The learned rollout's argmax over the placements (linear or nnue, from the weights file);
// `next` is the piece after this one in the sequence (an nnue v2 input).
static LockPlacement pickLearned(const GameState &state, const Piece *piece, int next,
                                 const std::vector<LockPlacement> &placements, long long &scored,
                                 std::vector<double> *scoresOut = nullptr) {
  const int band = (state.level >= 19) + (state.level >= 29);
  const float *w = W[band];
  std::vector<Acc> h(H), base(H);
  std::vector<double> z(H2);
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
  double best = 0;
  size_t bestI = 0;
  for (size_t i = 0; i < placements.size(); i++) {
    const int cleared = getNewBoardAndLinesCleared(state.board, placements[i], board);
    double s;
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
    if (scoresOut)
      scoresOut->push_back(s);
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
  double playoutMs = 0, inputsMs = 0, waitMs = 0; // GPU rollout: building inputs, waiting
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

// One playout from a pair's state along `seq`. All playouts of a request advance together, one
// move at a time (lockstep), so a GPU can score every candidate of a step in one call; each
// playout's result does not depend on the others, so this equals playing them one by one.
struct Run {
  GameState state;
  const int *seq;
  int nextPiece, i = 0;
  float reward = 0;
  bool logStates, done = false;
  // result: a leaf (reward, fe, meta, rows) or a fixed score (a death)
  bool leaf = false;
  float fixed = 0, fe = 0;
  int meta[5];
  unsigned rows[44];
  std::string states;
  // this step
  EvalContext stepContext;
  bool useStep = false;
  std::vector<LockPlacement> placements;
};

static const EvalContext *ctxOf(const Run &r, const Search &S) {
  return r.useStep ? &r.stepContext : &S.root;
}
static int afterPiece(const Run &r, int length) {
  return r.i + 1 < length ? r.seq[r.i + 1] : r.nextPiece;
}

// The placements of this step's piece; a piece without one ends the playout (StackRabbit's
// deathCoef). Returns whether the playout needs a choice.
static bool prepare(Run &r, const Search &S, int length) {
  const char *timeline = S.ranges[rangeIndex(r.state.level)].inputFrameTimeline;
  r.useStep = S.srRollout;
  if (S.srRollout) { // as hybrid_lookup's leafSequence
    r.stepContext = getEvalContext(r.state, S.ranges, false, S.aggression);
    timeline = r.stepContext.pieceRangeContext.inputFrameTimeline;
  }
  if (r.logStates) { // level, lines, piece, next piece, 20 rows: a position the rollout faced
    ints(r.states, {r.state.level, r.state.lines, r.seq[r.i], afterPiece(r, length)});
    for (int k = 0; k < 20; k++)
      ints(r.states, {(int)(r.state.board[k] & FULL_ROW)});
  }
  r.placements.clear();
  fastMoveSearch(r.state, &PIECE_LIST[r.seq[r.i]], timeline, r.placements);
  if (r.placements.empty()) {
    r.fixed = ctxOf(r, S)->weights.deathCoef;
    r.done = true;
    return false;
  }
  return true;
}

// The C++ choice: StackRabbit's pickLockPlacement or the learned rollout from the weights file.
static LockPlacement chooseHere(Run &r, const Search &S, int length, long long &scored) {
  if (S.srRollout) {
    scored += (long long)r.placements.size();
    return pickLockPlacement(r.state, ctxOf(r, S), r.placements);
  }
  return pickLearned(r.state, &PIECE_LIST[r.seq[r.i]], afterPiece(r, length), r.placements,
                     scored);
}

// Play the chosen placement: the last move makes a leaf, earlier ones add their line-clear reward.
static void apply(Run &r, const Search &S, const LockPlacement &best, int length) {
  const EvalContext *ctx = ctxOf(r, S);
  const Piece *piece = &PIECE_LIST[r.seq[r.i]];
  GameState next = advanceGameState(r.state, best, ctx);
  if (r.i == length - 1) {
    if (S.srRollout) {
      EvalContext contextRaw = *ctx;
      if (contextRaw.aiMode != S.root.aiMode) {
        contextRaw.aiMode = S.root.aiMode;
        contextRaw.weights = getWeights(S.root.aiMode, false, S.aggression);
        contextRaw.shouldRewardLineClears = (S.root.aiMode == LINEOUT);
        next = advanceGameState(r.state, best, &contextRaw);
      }
      r.fe = fastEval(r.state, next, best, &contextRaw);
    }
    const int m[5] = {r.state.level, r.state.lines, r.nextPiece, next.lines - r.state.lines, best.y};
    std::copy(m, m + 5, r.meta);
    for (int k = 0; k < 20; k++) {
      r.rows[k] = r.state.board[k] & FULL_ROW;
      r.rows[20 + k] = next.board[k] & FULL_ROW;
    }
    pieceRows(piece, best, r.rows + 40);
    r.leaf = r.done = true;
    return;
  }
  r.reward += getLineClearFactor(next.lines - r.state.lines, S.root.weights,
                                 S.root.shouldRewardLineClears, r.state.lines, S.root.lineoutAt29);
  r.state = next;
  r.i++;
}

static void emit(const Run &r, const Search &S, Out &out) {
  out.states += r.states;
  if (!r.leaf) {
    num(out.s, r.fixed);
    return;
  }
  out.s += "null,";
  num(out.reward, r.reward);
  if (S.srRollout)
    num(out.fe, r.fe);
  for (int v : r.meta)
    ints(out.meta, {v});
  for (unsigned v : r.rows)
    ints(out.rows, {(int)v});
}

static const size_t INPUT_THREADS = 8; // threads building GPU rollout inputs

// The protocol channel: the process's original stdout. main() points file descriptor 1 at stderr,
// so the engine's own diagnostic printf output (e.g. move_result.cpp's "PANIK A" board dumps on
// rare near-top-out placements) can never land inside a binary block or a JSON line. It used to:
// that desynchronised the GPU protocol and hung game threads (12-08).
static FILE *proto = stdout;
static void writeBin(const void *p, size_t n) { fwrite(p, 1, n, proto); }
static void flushOut() { fflush(proto); }
// Every binary block ends with this word; the caller checks it, so any desync fails loudly.
static const int32_t BLOCK_END = 0x4B434F42; // "BOCK"
static void endBlock() {
  writeBin(&BLOCK_END, sizeof(BLOCK_END));
  flushOut();
}

// The GPU choice for every live playout of a step (rollout "gpu"). A failed request ends with
// int32 {-1, length, 0} and a JSON error message of that length instead (main). Writes
//   int32 {1, live, candidates}, int32 count per live playout, uint8 cells[candidates][25],
//   int16 indices[candidates][51]   (v3Inputs)
//   [rollout "gpucheck" only: float64 scores[candidates] of the weights file's network, here]
// and reads int32 live, int16 choice per live playout (an index into its placements).
static bool chooseGpu(std::vector<Run *> &live, int length, std::vector<int> &choice,
                      long long &scored, bool check, Out &out) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> counts;
  for (Run *r : live)
    counts.push_back((int32_t)r->placements.size());
  // inputs of the live playouts in contiguous slices, one per thread, joined in order
  const int threads = (int)std::max<size_t>(1, std::min<size_t>(INPUT_THREADS, live.size() / 64));
  std::vector<std::vector<uint8_t>> partBits(threads);
  std::vector<std::vector<int16_t>> partIdx(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++)
    pool.emplace_back([&, t] {
      for (size_t k = live.size() * t / threads; k < live.size() * (t + 1) / threads; k++) {
        Run *r = live[k];
        v3Inputs(r->state, &PIECE_LIST[r->seq[r->i]], afterPiece(*r, length), r->placements,
                 partBits[t], partIdx[t]);
      }
    });
  for (std::thread &th : pool)
    th.join();
  std::vector<uint8_t> bits;
  std::vector<int16_t> idx;
  for (int t = 0; t < threads; t++) {
    bits.insert(bits.end(), partBits[t].begin(), partBits[t].end());
    idx.insert(idx.end(), partIdx[t].begin(), partIdx[t].end());
  }
  const int32_t hdr[3] = {1, (int32_t)live.size(), (int32_t)(bits.size() / 25)};
  long long total = 0;
  for (int32_t c : counts)
    total += c;
  if (bits.size() != 25 * (size_t)hdr[2] || idx.size() != (size_t)V3_EXTRAS * hdr[2]
      || total != hdr[2])
    return false; // inconsistent block sizes: the request fails (error header), never a stall
  scored += hdr[2];
  const auto t1 = std::chrono::steady_clock::now();
  out.inputsMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
  writeBin(hdr, sizeof(hdr));
  writeBin(counts.data(), counts.size() * sizeof(int32_t));
  writeBin(bits.data(), bits.size());
  writeBin(idx.data(), idx.size() * sizeof(int16_t));
  if (check) { // the C++ scores of the same candidates, for the GPU parity test
    std::vector<double> here;
    long long unused = 0;
    for (Run *r : live)
      pickLearned(r->state, &PIECE_LIST[r->seq[r->i]], afterPiece(*r, length), r->placements,
                  unused, &here);
    writeBin(here.data(), here.size() * sizeof(double));
  }
  endBlock();
  int32_t n = -1;
  std::vector<int16_t> got(live.size());
  if (!std::cin.read((char *)&n, sizeof(n)) || n != (int32_t)live.size()
      || !std::cin.read((char *)got.data(), (std::streamsize)(got.size() * sizeof(int16_t))))
    return false;
  out.waitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1)
                    .count();
  for (size_t k = 0; k < live.size(); k++) {
    if (got[k] < 0 || got[k] >= counts[k])
      return false;
    choice[k] = got[k];
  }
  return true;
}

// Play every run to its end, all advancing one move per round.
static bool playAll(std::vector<Run> &runs, const Search &S, int length, bool gpu, bool check,
                    Out &out) {
  long long &scored = out.scored;
  std::vector<Run *> live;
  std::vector<int> choice;
  for (int step = 0; step < length; step++) {
    live.clear();
    for (Run &r : runs)
      if (!r.done && prepare(r, S, length))
        live.push_back(&r);
    if (live.empty())
      break;
    if (gpu) {
      choice.assign(live.size(), 0);
      if (!chooseGpu(live, length, choice, scored, check, out))
        return false;
      for (size_t k = 0; k < live.size(); k++)
        apply(*live[k], S, live[k]->placements[choice[k]], length);
    } else {
      for (Run *r : live)
        apply(*r, S, chooseHere(*r, S, length, scored), length);
    }
  }
  return true;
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

// Policy shortlist (PAIRS = "policy"): this driver lists every legal placement, from the true
// states (the second piece on the state after the first placement: its level, lines and gravity),
// and the caller only scores them and answers with indices, so the caller never decides
// legality. Per placement: key (int8 rotation, x, y), packed afterstate cells, lines cleared and
// the 9 raw D-T features (float32, stackkit_net.data.pack.dt_features).
struct PolicyBlock {
  std::vector<int8_t> keys;
  std::vector<uint8_t> bits, cleared;
  std::vector<float> dt;
};

static void policyInputs(const GameState &state, const Piece *piece,
                         const std::vector<LockPlacement> &ps, PolicyBlock &b) {
  unsigned before[20], after[20], piece4[4];
  unsigned int board[20];
  rows20(state.board, before);
  for (const LockPlacement &p : ps) {
    const int c = getNewBoardAndLinesCleared(state.board, p, board);
    rows20(board, after);
    pieceRows(piece, p, piece4);
    b.keys.insert(b.keys.end(), {(int8_t)p.rotationIndex, (int8_t)p.x, (int8_t)p.y});
    packCells(after, b.bits);
    b.cleared.push_back((uint8_t)c);
    float f[9];
    dtFeatures(before, after, piece4, p.y, f);
    b.dt.insert(b.dt.end(), f, f + 9);
  }
}

static void writeBlock(const PolicyBlock &b) {
  writeBin(b.keys.data(), b.keys.size());
  writeBin(b.bits.data(), b.bits.size());
  writeBin(b.cleared.data(), b.cleared.size());
  writeBin(b.dt.data(), b.dt.size() * sizeof(float));
}

// The caller's answer: int32 count, then count int16 values.
static bool readAnswer(std::vector<int16_t> &out) {
  int32_t k = -1;
  if (!std::cin.read((char *)&k, sizeof(k)) || k < 0 || k > (1 << 20))
    return false;
  out.resize(k);
  return !k || (bool)std::cin.read((char *)out.data(), (std::streamsize)(k * sizeof(int16_t)));
}

// The exchange: int32 {2, first placements, 0} + their block; answer: indices of the first
// placements to expand. int32 {3, expanded, seconds}, int32 count / level / lines after the first
// placement per expanded one, + the seconds' block (grouped by first); answer: pairs as (index into
// the expanded list, index into that first's seconds). Returns "" or an error message.
static std::string policyPairs(const GameState &state, const Piece *cur, const Piece *next,
                               const char *timeline, const Search &S, std::vector<Pair> &pairs,
                               std::vector<std::string> &order) {
  std::vector<LockPlacement> firsts;
  fastMoveSearch(state, cur, timeline, firsts);
  PolicyBlock b1;
  policyInputs(state, cur, firsts, b1);
  const int32_t h1[3] = {2, (int32_t)firsts.size(), 0};
  writeBin(h1, sizeof(h1));
  writeBlock(b1);
  endBlock();
  std::vector<int16_t> kept;
  if (!readAnswer(kept))
    return "bad answer to the first placements";
  std::vector<GameState> after1;
  std::vector<std::vector<LockPlacement>> seconds;
  std::vector<int32_t> counts, levels, lineCounts;
  PolicyBlock b2;
  for (int16_t j : kept) {
    if (j < 0 || j >= (int)firsts.size())
      return "first placement index out of range";
    after1.push_back(advanceGameState(state, firsts[j], &S.root));
    seconds.emplace_back();
    fastMoveSearch(after1.back(), next, timeline, seconds.back());
    policyInputs(after1.back(), next, seconds.back(), b2);
    counts.push_back((int32_t)seconds.back().size());
    levels.push_back(after1.back().level);
    lineCounts.push_back(after1.back().lines);
  }
  const int32_t h2[3] = {3, (int32_t)kept.size(), (int32_t)b2.cleared.size()};
  writeBin(h2, sizeof(h2));
  writeBin(counts.data(), counts.size() * sizeof(int32_t));
  writeBin(levels.data(), levels.size() * sizeof(int32_t));
  writeBin(lineCounts.data(), lineCounts.size() * sizeof(int32_t));
  writeBlock(b2);
  endBlock();
  std::vector<int16_t> chosen;
  if (!readAnswer(chosen) || chosen.size() % 2)
    return "bad answer to the pairs";
  for (size_t q = 0; q < chosen.size(); q += 2) {
    const int j = chosen[q], i = chosen[q + 1];
    if (j < 0 || j >= (int)kept.size() || i < 0 || i >= (int)seconds[j].size())
      return "pair index out of range";
    const LockPlacement &p1 = firsts[kept[j]], &p2 = seconds[j][i];
    const GameState &s1 = after1[j];
    const GameState s2 = advanceGameState(s1, p2, &S.root);
    const float reward =
        getLineClearFactor(s1.lines - state.lines, S.root.weights, S.root.shouldRewardLineClears,
                           state.lines, S.root.lineoutAt29)
        + getLineClearFactor(s2.lines - s1.lines, S.root.weights, S.root.shouldRewardLineClears,
                             s1.lines, S.root.lineoutAt29);
    const std::string k = key(p1.rotationIndex, p1.x, p1.y);
    if (std::find(order.begin(), order.end(), k) == order.end())
      order.push_back(k);
    pairs.push_back({k, key(p2.rotationIndex, p2.x, p2.y), reward, true, s2});
  }
  return "";
}

static std::string run(const std::string &line) {
  std::vector<std::string> f;
  std::stringstream ss(line.size() > 201 ? line.substr(201) : "");
  for (std::string x; std::getline(ss, x, '|');)
    f.push_back(x);
  bool ok = line.size() > 201 && line[200] == '|' && f.size() == 13
            && line.find_first_not_of("01") == 200 && f[2].size() == 1 && f[3].size() == 1
            && f[2][0] >= '0' && f[2][0] <= '6' && f[3][0] >= '0' && f[3][0] <= '6'
            && !f[4].empty() && f[4].find_first_not_of("X.") == std::string::npos
            && f[9] == "-1"
            && (f[11] == "w" || f[11] == "wlog" || f[11] == "sr" || f[11] == "gpu"
                || f[11] == "gpucheck");
  if (!ok)
    return "{\"error\":\"expected board|level|lines|cur|next|timeline|playouts|length|breadth|"
           "aggression|-1|PAIRS|w or sr|SEQS|\"}";
  const bool check = f[11] == "gpucheck", gpu = f[11] == "gpu" || check;
  if (f[11] != "sr" && f[11] != "gpu" && !haveWeights)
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
  const bool policy = f[10] == "policy";
  if (policy) {
    const std::string err = policyPairs(state, cur, next, rootTimeline, S, pairs, order);
    if (!err.empty())
      return "{\"error\":\"" + err + "\"}";
  } else if (f[10] == "sr") { // StackRabbit's shortlist, as hybrid_lookup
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
  std::vector<Run> runs;
  for (const Pair &p : pairs) {
    pairJson += "[\"" + p.first + "\",";
    num(pairJson, p.reward);
    pairJson += p.played ? "1]," : "0],";
    secondJson += "\"" + p.second + "\",";
    if (!p.played)
      continue;
    for (int i = 0; i < n; i++) {
      Run r;
      r.state = p.state;
      r.seq = sequences + i * stride;
      r.nextPiece = length < stride ? r.seq[length] : -1;
      r.logStates = S.logStates && i < LOGGED_PLAYOUTS;
      runs.push_back(std::move(r));
    }
  }
  if (check && (kind != NNUE || nnueVersion != 3))
    return "{\"error\":\"gpucheck needs an nnue 3 weights file\"}";
  if (!playAll(runs, S, length, gpu, check, out))
    return "{\"error\":\"bad GPU choices\"}";
  for (const Run &r : runs)
    emit(r, S, out);
  if (gpu || policy) { // end of the binary blocks
    const int32_t hdr[3] = {0, 0, 0};
    writeBin(hdr, sizeof(hdr));
  }
  out.playoutMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::string orderJson;
  for (const std::string &k : order)
    orderJson += "\"" + k + "\",";
  char tail[160];
  snprintf(tail, sizeof(tail),
           ",\"scored\":%lld,\"playout_ms\":%.3f,\"inputs_ms\":%.3f,\"gpu_wait_ms\":%.3f",
           out.scored, out.playoutMs, out.inputsMs, out.waitMs);
  return "{\"order\":" + jsonList(orderJson) + ",\"pairs\":" + jsonList(pairJson)
         + ",\"second\":" + jsonList(secondJson) + ",\"n\":" + std::to_string(n)
         + ",\"s\":" + jsonList(out.s) + ",\"reward\":" + jsonList(out.reward)
         + ",\"fe\":" + jsonList(out.fe) + ",\"meta\":" + jsonList(out.meta)
         + ",\"rows\":" + jsonList(out.rows) + ",\"states\":" + jsonList(out.states) + tail;
}

// Whether a request uses binary blocks (rollout "gpu" or "gpucheck", or the "policy" shortlist): its
// caller then reads binary headers, so an error must come as a header too, never as a JSON line.
static bool gpuRequest(const std::string &line) {
  std::vector<std::string> f;
  std::stringstream ss(line.size() > 201 ? line.substr(201) : "");
  for (std::string x; std::getline(ss, x, '|');)
    f.push_back(x);
  return f.size() > 11 && (f[11] == "gpu" || f[11] == "gpucheck" || f[10] == "policy");
}

int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY); // GPU step blocks are binary; lines end in \n only
  _setmode(_fileno(stdin), _O_BINARY);
#endif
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
    if (result.rfind("{\"error\"", 0) == 0 && gpuRequest(line)) {
      // int32 {-1, message length, 0}, then the message (the JSON error object) as bytes
      const int32_t hdr[3] = {-1, (int32_t)result.size(), 0};
      writeBin(hdr, sizeof(hdr));
      writeBin(result.data(), result.size());
      flushOut();
      continue;
    }
    if (result.rfind("{\"error\"", 0) != 0) {
      char ms[48];
      snprintf(ms, sizeof(ms), ",\"ms\":%.3f}",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count());
      result += ms;
    }
    result.push_back('\n');
    writeBin(result.data(), result.size());
    flushOut();
  }
  return 0;
}
