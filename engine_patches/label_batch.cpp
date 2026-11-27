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
// label_batch.cpp: batch soft-label driver, modelled on src/benchmark/run_agent.cpp.
// Reads one pipe string per stdin line (the standard 10-field mainProcess format, see
// docs/engine_endpoints.md), runs GET_LOCK_VALUE_LOOKUP on it, and writes one JSON line per
// input to stdout, flushed per line:
//   {"input":..., "engineCommit":..., "requestType":"GET_LOCK_VALUE_LOOKUP", <parsed fields>,
//    "terminal":bool, "ratings":{"rot|x|y":rating,...}, "ms":...}
// or {"input":..., "engineCommit":..., "error":"..."} when the engine rejects the request.
// "terminal" is true when the current piece has no legal placement (empty ratings).
// Optional argument: label_batch [sequenceOffset]. Playouts then use rows sequenceOffset..
// of the canonical piece-sequence batches instead of rows 0.. (independent playouts for the
// label-noise report); records then carry "sequenceOffset". Requires offset + playoutCount <=
// CANONICAL_SEQUENCE_BATCH_SIZE.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src -DENGINE_COMMIT=\"<sha>\"
//       label_batch.cpp -o label_batch

#include "backend/main.cpp"
#include <chrono>
#include <iostream>
#include <string>

#ifndef ENGINE_COMMIT
#define ENGINE_COMMIT "unknown"
#endif

static const char *FIELD_NAMES[10] = {"level",        "lines",         "curPiece",
                                      "nextPiece",    "timeline",      "playoutCount",
                                      "playoutLength", "pruningBreadth", "aggression",
                                      "dasCharge"};

// Only called after mainProcess accepted the input, so every field is already validated:
// numbers are plain integers, timeline is X/. and aggression is safe/aggro/hyper.
static std::string formatFields(const std::string &input) {
  std::string out;
  size_t start = 201;
  for (int i = 0; i < 10; i++) {
    size_t end = input.find('|', start);
    std::string value = input.substr(start, end - start);
    bool quoted = (i == 4 || i == 8);
    out += std::string(",\"") + FIELD_NAMES[i] + "\":" + (quoted ? "\"" + value + "\"" : value);
    start = end + 1;
  }
  return out;
}

int main(int argc, char **argv) {
  const int offset = argc > 1 ? std::stoi(argv[1]) : 0;
  if (offset < 0 || offset >= CANONICAL_SEQUENCE_BATCH_SIZE) {
    std::cerr << "sequenceOffset must be in [0, " << CANONICAL_SEQUENCE_BATCH_SIZE << ")\n";
    return 1;
  }
  // getLockValueLookup always plays from row 0 of the batch, so shift the batches instead.
  for (int i = 0; i < 7; i++)
    canonicalPieceSequencesForLastPiece[i] += offset * SEQUENCE_LENGTH;
  const std::string offsetField =
      offset ? ",\"sequenceOffset\":" + std::to_string(offset) : std::string();
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    std::string head = "{\"input\":\"" + escapeJsonString(line) + "\",\"engineCommit\":\""
                       + ENGINE_COMMIT + "\"" + offsetField;
    if (line.size() > 402 && line[401] == '|') {
      std::cout << head << ",\"error\":\"label_batch takes one board per line\"}\n";
      std::cout.flush();
      continue;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string result = mainProcess(line.c_str(), GET_LOCK_VALUE_LOOKUP);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
    if (result.empty() || result[0] != '{') {
      std::cout << head << ",\"error\":\"" << escapeJsonString(result) << "\"}\n";
    } else {
      char msBuf[32];
      snprintf(msBuf, sizeof(msBuf), "%.3f", ms);
      std::cout << head << ",\"requestType\":\"GET_LOCK_VALUE_LOOKUP\"" << formatFields(line)
                << ",\"terminal\":" << (result == "{}" ? "true" : "false")
                << ",\"ratings\":" << result << ",\"ms\":" << msBuf << "}\n";
    }
    std::cout.flush();
  }
  return 0;
}
