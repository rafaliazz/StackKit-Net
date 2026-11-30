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
// oracle_reseed.cpp: StackRabbit's generate_oracle, unchanged, on independent playout sequences.
// The canonical batches hold exactly 8,000 rows per last piece, all of which generate_oracle
// uses (1,000 round-1 + 7,000 round-3), so no sequence offset gives disjoint rows. Instead this
// replaces the seven per-last-piece batches with fresh ones drawn from StackRabbit's transition
// table (piece_rng.cpp) by mt19937(seed), the same draw as teacher_game.cpp. Everything else
// (search, playout budget, rounds, output) is generate_oracle's own code. Used for the oracle
// self-agreement (ceiling) run.
//
// Usage: oracle_reseed seed [startPos] [endPos]   (paths as generate_oracle)
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src oracle_reseed.cpp -o oracle_reseed

#define main generate_oracle_main
#include "benchmark/generate_oracle.cpp"
#undef main

#include <random>
#include <vector>

int main(int argc, const char *argv[]) {
  if (argc < 2) {
    printf("usage: oracle_reseed seed [startPos] [endPos]\n");
    return 1;
  }
  std::mt19937 gen(std::stoul(argv[1]));
  static std::vector<int> batches[7];
  for (int last = 0; last < 7; last++) {
    std::vector<int> &b = batches[last];
    b.resize(CANONICAL_SEQUENCE_BATCH_SIZE * SEQUENCE_LENGTH);
    for (int row = 0; row < CANONICAL_SEQUENCE_BATCH_SIZE; row++) {
      int prev = last;
      for (int e = 0; e < SEQUENCE_LENGTH; e++) {
        int r = gen() % 64, next = 0; // exact: 64 divides 2^32
        for (int i = 0; i < 7; i++) {
          int chance = transitionProbability[pieceIndexToTableIndex[prev]][i];
          if (r < chance) {
            next = tableIndexToPieceIndex[i];
            break;
          }
          r -= chance;
        }
        b[row * SEQUENCE_LENGTH + e] = prev = next;
      }
    }
    canonicalPieceSequencesForLastPiece[last] = b.data();
  }
  argv[1] = argv[0]; // drop the seed: generate_oracle reads [startPos] [endPos]
  return generate_oracle_main(argc - 1, argv + 1);
}
