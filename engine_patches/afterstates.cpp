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
// afterstates.cpp: legal placements and their resulting boards, from StackRabbit's own move
// search (fastMoveSearch, tap mode, as GET_LOCK_VALUE_LOOKUP uses) and lock/clear code
// (getNewBoardAndLinesCleared). The engine state is set up as in mainProcess.
// Reads one line per position on stdin: board(200 chars 0/1)|level|lines|curPiece|timeline
// Writes one JSON line per input, flushed per line:
//   {"c":[["rot|x|y",linesCleared,[20 rows after clear],[4 piece rows from y]],...]}
// Rows are 10-bit ints, bit 9 = column 0, row 0 = top; piece rows are rows y..y+3 of the
// placed piece before clearing. "c" is empty when the piece has no legal placement.
// On a malformed line: {"error":"..."}.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src afterstates.cpp -o afterstates

#include "backend/main.cpp"
#include <iostream>
#include <sstream>
#include <string>

static std::string rows(const unsigned int *r, int n) {
  std::string s = "[";
  for (int i = 0; i < n; i++)
    s += (i ? "," : "") + std::to_string(r[i] & FULL_ROW);
  return s + "]";
}

int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    std::stringstream ss(line.size() > 201 ? line.substr(201) : "");
    std::string level, lines, cur, timeline;
    if (line.size() < 201 || line[200] != '|' || !std::getline(ss, level, '|')
        || !std::getline(ss, lines, '|') || !std::getline(ss, cur, '|')
        || !std::getline(ss, timeline, '|') || cur.size() != 1 || cur[0] < '0' || cur[0] > '6'
        || timeline.find_first_not_of("X.") != std::string::npos) {
      std::cout << "{\"error\":\"expected board|level|lines|curPiece|timeline\"}" << std::endl;
      continue;
    }
    GameState state = {{}, {}, 0, 0, std::stoi(lines), std::stoi(level)};
    encodeBoard(line.c_str(), state.board);
    getSurfaceArray(state.board, state.surfaceArray);
    std::pair<int, float> holes = updateSurfaceAndHoles(state.surfaceArray, state.board, 9, false);
    state.numTrueHoles = holes.first;
    state.numPartialHoles = holes.second;
    const char *tl = timeline.c_str();
    const PieceRangeContext ranges[4] = {
        getPieceRangeContext(tl, 1, true), getPieceRangeContext(tl, 1, false),
        getPieceRangeContext(tl, 2, false), getPieceRangeContext(tl, 3, false)};
    const EvalContext context = getEvalContext(state, ranges, false, SAFE);
    holes = updateSurfaceAndHoles(state.surfaceArray, state.board,
                                  context.countWellHoles ? -1 : context.wellColumn,
                                  context.aiMode == DIG);
    state.numTrueHoles = holes.first;
    state.numPartialHoles = holes.second;

    const Piece *piece = &PIECE_LIST[cur[0] - '0'];
    std::vector<LockPlacement> placements;
    fastMoveSearch(state, piece, context.pieceRangeContext.inputFrameTimeline, placements);
    std::string out = "{\"c\":[";
    for (size_t i = 0; i < placements.size(); i++) {
      const LockPlacement &p = placements[i];
      unsigned int after[20], pieceRows[4];
      int cleared = getNewBoardAndLinesCleared(state.board, p, after);
      for (int k = 0; k < 4; k++)
        pieceRows[k] = SHIFTBY(piece->rowsByRotation[p.rotationIndex][k], p.x);
      out += (i ? ",[\"" : "[\"") + std::to_string(p.rotationIndex) + "|" + std::to_string(p.x)
             + "|" + std::to_string(p.y) + "\"," + std::to_string(cleared) + "," + rows(after, 20)
             + "," + rows(pieceRows, 4) + "]";
    }
    std::cout << out << "]}" << std::endl;
  }
  return 0;
}
