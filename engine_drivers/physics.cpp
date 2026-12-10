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
// physics.cpp: StackRabbit's NES rules as a C ABI for stackkit_net.py_search (ctypes, in-process).
// No search here: only legal placements (fastMoveSearch, tap mode), the state after a placement
// (advanceGameState: lines, level), the line-clear reward (getLineClearFactor) and StackRabbit's
// pickLockPlacement (the "sr" rollout). States and placements are the engine's own structs, held
// by the caller as opaque bytes; contexts as engine_drivers/own_search.cpp sets them up.
//
// Modes (which context a state is played with, as own_search.cpp):
//   0 root    root timeline, root context          (the searched pairs)
//   1 learned timeline of the state's gravity, root context      (learned rollout steps)
//   2 sr      getEvalContext of the state, its timeline and context (pickLockPlacement steps)
//
// Build (scripts/build_engine.py): g++ -O2 -std=c++17 -shared -static -I<StackRabbit>/src
//   physics.cpp -o physics.dll

#include "backend/main.cpp"
#include "dt_features.hpp"
#include <cstdint>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Root {
  char timeline[64]; // the contexts point into it
  PieceRangeContext ranges[4];
  EvalContext root;
  AggressionLevel aggression;
};

static int rangeIndex(int level) { return isGravityDoubled(level) ? 0 : getGravity(level); }

static EvalContext contextOf(const Root &R, const GameState &s, int mode) {
  if (mode == 2)
    return getEvalContext(s, R.ranges, false, R.aggression);
  EvalContext c = R.root;
  if (mode == 1)
    c.pieceRangeContext.inputFrameTimeline = R.ranges[rangeIndex(s.level)].inputFrameTimeline;
  return c;
}

API int sk_sizes(int *out) {
  out[0] = sizeof(Root);
  out[1] = sizeof(GameState);
  out[2] = sizeof(LockPlacement);
  return 3;
}

// The root of a search: state and contexts as own_search.cpp's run() (tap mode, aggression safe).
// board: 200 chars '0'/'1', row 0 = top. Returns the root's deathCoef via *death; 0 or -1 (bad).
API int sk_root(Root *R, GameState *state, const char *board, int level, int lines,
                const char *timeline, float *death) {
  if (strlen(timeline) >= sizeof(R->timeline) || strspn(board, "01") != 200)
    return -1;
  strcpy(R->timeline, timeline);
  *state = {{}, {}, 0, 0, lines, level};
  encodeBoard(board, state->board);
  getSurfaceArray(state->board, state->surfaceArray);
  std::pair<int, float> holes = updateSurfaceAndHoles(state->surfaceArray, state->board, 9, false);
  state->numTrueHoles = holes.first;
  state->numPartialHoles = holes.second;
  R->ranges[0] = getPieceRangeContext(R->timeline, 1, true);
  R->ranges[1] = getPieceRangeContext(R->timeline, 1, false);
  R->ranges[2] = getPieceRangeContext(R->timeline, 2, false);
  R->ranges[3] = getPieceRangeContext(R->timeline, 3, false);
  R->aggression = SAFE;
  R->root = getEvalContext(*state, R->ranges, false, R->aggression);
  holes = updateSurfaceAndHoles(state->surfaceArray, state->board,
                                R->root.countWellHoles ? -1 : R->root.wellColumn,
                                R->root.aiMode == DIG);
  state->numTrueHoles = holes.first;
  state->numPartialHoles = holes.second;
  *death = R->root.weights.deathCoef;
  return 0;
}

// The legal placements of pieces[i] on states[i] (i < n), all concatenated in state order.
// Per state: count, deathCoef of its context, and (mode 2) pickLockPlacement's index (-1 if it
// picked none of them; else -1). Per placement: the LockPlacement, key (rotation, x, y), the 20
// rows after line clears, lines cleared, the piece's 4 rows from y, and the 9 D-T features
// (own_search.cpp dtFeatures, pack.DT_NAMES order). Returns the total, or -1 past `cap`.
API long long sk_list(int n, Root *const *roots, const GameState *states, const int *pieces,
                      int mode, long long cap, int32_t *count, float *death, int32_t *choice,
                      LockPlacement *pl, int8_t *keys, uint16_t *after, uint8_t *cleared,
                      uint16_t *piece, float *dt) {
  long long at = 0;
  std::vector<LockPlacement> ps;
  for (int i = 0; i < n; i++) {
    const Root &R = *roots[i];
    const GameState &s = states[i];
    const EvalContext ctx = contextOf(R, s, mode);
    const Piece *p = &PIECE_LIST[pieces[i]];
    ps.clear();
    fastMoveSearch(s, p, ctx.pieceRangeContext.inputFrameTimeline, ps);
    count[i] = (int32_t)ps.size();
    death[i] = ctx.weights.deathCoef;
    choice[i] = -1;
    if (at + (long long)ps.size() > cap)
      return -1;
    if (mode == 2 && !ps.empty()) {
      const LockPlacement b = pickLockPlacement(s, &ctx, ps);
      for (size_t k = 0; k < ps.size(); k++)
        if (ps[k].x == b.x && ps[k].y == b.y && ps[k].rotationIndex == b.rotationIndex
            && ps[k].tuckFrame == b.tuckFrame && ps[k].tuckInput == b.tuckInput) {
          choice[i] = (int32_t)k;
          break;
        }
    }
    unsigned before[20], rows[20], p4[4];
    unsigned int board[20];
    rows20(s.board, before);
    for (const LockPlacement &q : ps) {
      const int c = getNewBoardAndLinesCleared(s.board, q, board);
      rows20(board, rows);
      pieceRows(p, q, p4);
      pl[at] = q;
      keys[3 * at] = (int8_t)q.rotationIndex;
      keys[3 * at + 1] = (int8_t)q.x;
      keys[3 * at + 2] = (int8_t)q.y;
      for (int r = 0; r < 20; r++)
        after[20 * at + r] = (uint16_t)rows[r];
      for (int k = 0; k < 4; k++)
        piece[4 * at + k] = (uint16_t)p4[k];
      cleared[at] = (uint8_t)c;
      dtFeatures(before, rows, p4, q.y, dt + 9 * at);
      at++;
    }
  }
  return at;
}

// states[i] after placements[i] in the mode's context (advanceGameState), and the line-clear
// reward with the root's weights (getLineClearFactor, as own_search.cpp).
API void sk_advance(int n, Root *const *roots, const GameState *states, const LockPlacement *pl,
                    int mode, GameState *next, float *reward) {
  for (int i = 0; i < n; i++) {
    const Root &R = *roots[i];
    const EvalContext ctx = contextOf(R, states[i], mode);
    next[i] = advanceGameState(states[i], pl[i], &ctx);
    reward[i] = getLineClearFactor(next[i].lines - states[i].lines, R.root.weights,
                                   R.root.shouldRewardLineClears, states[i].lines,
                                   R.root.lineoutAt29);
  }
}
