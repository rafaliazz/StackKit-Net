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
// placements.hpp: legal placements and their resulting boards, shared by afterstates.cpp and
// student_game.cpp. Include after backend/main.cpp. Move search is fastMoveSearch in tap mode (as
// GET_LOCK_VALUE_LOOKUP uses), locking/clearing is getNewBoardAndLinesCleared, and the engine
// state is set up as in mainProcess.

#include <string>
#include <vector>

struct Afterstate {
  LockPlacement placement;
  std::string key; // "rot|x|y"
  int cleared;
  unsigned int after[20], pieceRows[4]; // rows after clear; piece rows from y before clearing
};

// board: 200 chars of 0/1, row 0 = top.
static std::vector<Afterstate> afterstates(const char *board, int level, int lines, int cur,
                                           const char *tl) {
  GameState state = {{}, {}, 0, 0, lines, level};
  encodeBoard(board, state.board);
  getSurfaceArray(state.board, state.surfaceArray);
  std::pair<int, float> holes = updateSurfaceAndHoles(state.surfaceArray, state.board, 9, false);
  state.numTrueHoles = holes.first;
  state.numPartialHoles = holes.second;
  const PieceRangeContext ranges[4] = {
      getPieceRangeContext(tl, 1, true), getPieceRangeContext(tl, 1, false),
      getPieceRangeContext(tl, 2, false), getPieceRangeContext(tl, 3, false)};
  const EvalContext context = getEvalContext(state, ranges, false, SAFE);
  holes = updateSurfaceAndHoles(state.surfaceArray, state.board,
                                context.countWellHoles ? -1 : context.wellColumn,
                                context.aiMode == DIG);
  state.numTrueHoles = holes.first;
  state.numPartialHoles = holes.second;

  const Piece *piece = &PIECE_LIST[cur];
  std::vector<LockPlacement> placements;
  fastMoveSearch(state, piece, context.pieceRangeContext.inputFrameTimeline, placements);
  std::vector<Afterstate> out(placements.size());
  for (size_t i = 0; i < placements.size(); i++) {
    Afterstate &a = out[i];
    a.placement = placements[i];
    const LockPlacement &p = placements[i];
    a.key = std::to_string(p.rotationIndex) + "|" + std::to_string(p.x) + "|"
            + std::to_string(p.y);
    a.cleared = getNewBoardAndLinesCleared(state.board, p, a.after);
    for (int k = 0; k < 4; k++)
      a.pieceRows[k] = SHIFTBY(piece->rowsByRotation[p.rotationIndex][k], p.x);
  }
  return out;
}

static std::string rowsJson(const unsigned int *r, int n) {
  std::string s = "[";
  for (int i = 0; i < n; i++)
    s += (i ? "," : "") + std::to_string(r[i] & FULL_ROW);
  return s + "]";
}

// [["rot|x|y",linesCleared,[20 rows after clear],[4 piece rows from y]],...]
static std::string afterstatesJson(const std::vector<Afterstate> &as) {
  std::string out = "[";
  for (size_t i = 0; i < as.size(); i++)
    out += (i ? ",[\"" : "[\"") + as[i].key + "\"," + std::to_string(as[i].cleared) + ","
           + rowsJson(as[i].after, 20) + "," + rowsJson(as[i].pieceRows, 4) + "]";
  return out + "]";
}
