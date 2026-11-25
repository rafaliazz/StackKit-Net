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
// teacher_game.cpp: plays one seeded game with StackRabbit as the teacher and labels sampled
// positions, modelled on src/backend/game_simulation.cpp (simulateGame) but with the next piece
// known, the request path of the live engine (mainProcess GET_MOVE), and a seeded piece RNG
// (StackRabbit's own transition table from piece_rng.cpp, drawn from mt19937(seed)).
//
// Usage: teacher_game seed startLevel timeline maxMoves firstSample spacing labelFrom
//                     teacherPlayouts teacherLength teacherBreadth labelPlayouts labelLength
//                     labelBreadth
// Move m (0-based) is labelled with GET_LOCK_VALUE_LOOKUP when m >= firstSample,
// (m - firstSample) % spacing == 0 and m >= labelFrom; the topped-out position is always
// labelled (terminal, empty ratings). Stdout, one JSON line per record, flushed per line:
//   {"seed","startLevel","move","sampled","board","level","lines","curPiece","nextPiece",
//    "timeline","teacherMove","engineCommit","requestType","playoutCount","playoutLength",
//    "pruningBreadth","aggression","terminal","hard","ratings","ms"[,"labelError"]}
// then {"gameEnd":true,"seed","moves","lines","level","reason":"topout"|"cap"}.
// "hard" is true when the lookup failed and the record falls back to the teacher's move.
// An engine error on GET_MOVE prints {"error":...} and exits 2.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src -DENGINE_COMMIT=\"<sha>\"
//       teacher_game.cpp -o teacher_game

#include "backend/main.cpp"
#include <chrono>
#include <iostream>
#include <random>
#include <string>

#ifndef ENGINE_COMMIT
#define ENGINE_COMMIT "unknown"
#endif

// Same draw as getRandomPiece (piece_rng.cpp), but from a seeded generator. gen() % 64 is exact
// (64 divides 2^32), so sequences are the same on every standard library.
static int nextPiece(int prev, std::mt19937 &gen) {
  int r = gen() % 64;
  for (int i = 0; i < 7; i++) {
    int chance = transitionProbability[pieceIndexToTableIndex[prev]][i];
    if (r < chance)
      return tableIndexToPieceIndex[i];
    r -= chance;
  }
  return 0; // unreachable: each row sums to 64
}

static std::string boardString(const unsigned int board[20]) {
  std::string s;
  for (int r = 0; r < 20; r++)
    for (int c = 9; c >= 0; c--)
      s += (board[r] >> c) & 1 ? '1' : '0';
  return s;
}

static std::string request(const std::string &board, int level, int lines, int cur, int next,
                           const std::string &timeline, int pc, int pl, int pb) {
  return board + "|" + std::to_string(level) + "|" + std::to_string(lines) + "|"
         + std::to_string(cur) + "|" + std::to_string(next) + "|" + timeline + "|"
         + std::to_string(pc) + "|" + std::to_string(pl) + "|" + std::to_string(pb) + "|safe|-1|";
}

int main(int argc, char **argv) {
  if (argc != 14) {
    std::cerr << "usage: teacher_game seed startLevel timeline maxMoves firstSample spacing "
                 "labelFrom teacherPlayouts teacherLength teacherBreadth labelPlayouts "
                 "labelLength labelBreadth\n";
    return 1;
  }
  const unsigned long seed = std::stoul(argv[1]);
  const int startLevel = std::stoi(argv[2]);
  const std::string timeline = argv[3];
  const int maxMoves = std::stoi(argv[4]), firstSample = std::stoi(argv[5]);
  const int spacing = std::stoi(argv[6]), labelFrom = std::stoi(argv[7]);
  const int tpc = std::stoi(argv[8]), tpl = std::stoi(argv[9]), tpb = std::stoi(argv[10]);
  const int lpc = std::stoi(argv[11]), lpl = std::stoi(argv[12]), lpb = std::stoi(argv[13]);

  std::mt19937 gen(seed);
  unsigned int board[20] = {};
  int level = startLevel, lines = 0;
  int cur, next = gen() % 7;
  const std::string head = "{\"seed\":" + std::to_string(seed)
                           + ",\"startLevel\":" + std::to_string(startLevel);
  std::string reason = "cap";
  int move = 0;
  for (; move < maxMoves; move++) {
    cur = next;
    next = nextPiece(cur, gen);
    const std::string b = boardString(board);
    std::string teacher =
        mainProcess(request(b, level, lines, cur, next, timeline, tpc, tpl, tpb).c_str(),
                    GET_MOVE);
    int rot, xOff, yOff;
    if (sscanf(teacher.c_str(), "[%d, %d, %d]", &rot, &xOff, &yOff) != 3) {
      std::cout << head << ",\"move\":" << move << ",\"error\":\"" << escapeJsonString(teacher)
                << "\"}" << std::endl;
      return 2;
    }
    const Piece *piece = &PIECE_LIST[cur];
    const bool dead = xOff > 999999; // NULL_LOCK_LOCATION sentinel, see main.cpp GET_MOVE
    const int x = xOff + INITIAL_X, y = yOff + piece->initialY;
    const std::string key =
        std::to_string(rot) + "|" + std::to_string(x) + "|" + std::to_string(y);
    const bool sampled =
        move >= firstSample && (move - firstSample) % spacing == 0 && move >= labelFrom;

    if (sampled || dead) {
      auto t0 = std::chrono::steady_clock::now();
      std::string label = mainProcess(
          request(b, level, lines, cur, next, timeline, lpc, lpl, lpb).c_str(),
          GET_LOCK_VALUE_LOOKUP);
      double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const bool ok = !label.empty() && label[0] == '{';
      char msBuf[32];
      snprintf(msBuf, sizeof(msBuf), "%.3f", ms);
      std::cout << head << ",\"move\":" << move << ",\"sampled\":" << (sampled ? "true" : "false")
                << ",\"board\":\"" << b << "\",\"level\":" << level << ",\"lines\":" << lines
                << ",\"curPiece\":" << cur << ",\"nextPiece\":" << next << ",\"timeline\":\""
                << timeline << "\",\"teacherMove\":"
                << (dead ? std::string("null") : "\"" + key + "\"")
                << ",\"engineCommit\":\"" << ENGINE_COMMIT
                << "\",\"requestType\":\"GET_LOCK_VALUE_LOOKUP\",\"playoutCount\":" << lpc
                << ",\"playoutLength\":" << lpl << ",\"pruningBreadth\":" << lpb
                << ",\"aggression\":\"safe\",\"terminal\":"
                << (ok && label == "{}" ? "true" : "false")
                << ",\"hard\":" << (ok || dead ? "false" : "true")
                << ",\"ratings\":" << (ok ? label : "{}") << ",\"ms\":" << msBuf;
      if (!ok)
        std::cout << ",\"labelError\":\"" << escapeJsonString(label) << "\"";
      std::cout << "}" << std::endl;
    }
    if (dead) {
      reason = "topout";
      break;
    }
    LockPlacement placement = {x, y, rot, -1, NO_TUCK_NOTATION, piece};
    unsigned int after[20];
    int cleared = getNewBoardAndLinesCleared(board, placement, after);
    for (int r = 0; r < 20; r++)
      board[r] = after[r] & FULL_ROW;
    if (cleared)
      level = getLevelAfterLineClears(level, lines, cleared);
    lines += cleared;
  }
  std::cout << "{\"gameEnd\":true,\"seed\":" << seed << ",\"moves\":" << move
            << ",\"lines\":" << lines << ",\"level\":" << level << ",\"reason\":\"" << reason
            << "\"}" << std::endl;
  return 0;
}
