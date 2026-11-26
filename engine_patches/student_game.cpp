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
// student_game.cpp: one seeded game in which the caller (the student) chooses every placement.
// Rules come from StackRabbit: legal placements and resulting boards from placements.hpp, level
// progression from getLevelAfterLineClears, and the piece sequence from the same seeded draw as
// teacher_game.cpp (mt19937(seed), StackRabbit's transition table), so a seed gives the same
// first pieces in both drivers.
//
// Usage: student_game seed startLevel timeline maxMoves
// Before each move, prints (flushed):
//   {"move","board","level","lines","curPiece","nextPiece","c":[afterstates, as afterstates.exe]}
// then reads one line "rot|x|y" naming one of the listed placements. The game ends when the
// current piece has no legal placement (top-out) or after maxMoves moves:
//   {"gameEnd":true,"seed","moves","lines","level","reason":"topout"|"cap"}
// An unknown placement prints {"error":...} and exits 2; closed stdin exits 3.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src student_game.cpp -o student_game

#include "backend/main.cpp"
#include "placements.hpp"
#include <iostream>
#include <random>
#include <string>

// Same as teacher_game.cpp.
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

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: student_game seed startLevel timeline maxMoves\n";
    return 1;
  }
  const unsigned long seed = std::stoul(argv[1]);
  const int startLevel = std::stoi(argv[2]);
  const std::string timeline = argv[3];
  const int maxMoves = std::stoi(argv[4]);

  std::mt19937 gen(seed);
  unsigned int board[20] = {};
  int level = startLevel, lines = 0;
  int cur, next = gen() % 7;
  std::string reason = "cap";
  int move = 0;
  for (; move < maxMoves; move++) {
    cur = next;
    next = nextPiece(cur, gen);
    const std::string b = boardString(board);
    const std::vector<Afterstate> as = afterstates(b.c_str(), level, lines, cur, timeline.c_str());
    if (as.empty()) {
      reason = "topout";
      break;
    }
    std::cout << "{\"move\":" << move << ",\"board\":\"" << b << "\",\"level\":" << level
              << ",\"lines\":" << lines << ",\"curPiece\":" << cur << ",\"nextPiece\":" << next
              << ",\"c\":" << afterstatesJson(as) << "}" << std::endl;
    std::string key;
    if (!std::getline(std::cin, key))
      return 3;
    if (!key.empty() && key.back() == '\r')
      key.pop_back();
    const Afterstate *chosen = nullptr;
    for (const Afterstate &a : as)
      if (a.key == key)
        chosen = &a;
    if (!chosen) {
      std::cout << "{\"error\":\"not a legal placement: " << escapeJsonString(key) << "\"}"
                << std::endl;
      return 2;
    }
    for (int r = 0; r < 20; r++)
      board[r] = chosen->after[r] & FULL_ROW;
    if (chosen->cleared)
      level = getLevelAfterLineClears(level, lines, chosen->cleared);
    lines += chosen->cleared;
  }
  std::cout << "{\"gameEnd\":true,\"seed\":" << seed << ",\"moves\":" << move
            << ",\"lines\":" << lines << ",\"level\":" << level << ",\"reason\":\"" << reason
            << "\"}" << std::endl;
  return 0;
}
