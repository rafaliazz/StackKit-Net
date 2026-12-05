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
// hybrid_lookup.cpp: StackRabbit's GET_LOCK_VALUE_LOOKUP search (tap mode, fixed breadth), but
// the final board of each normal playout is emitted as a leaf instead of being scored, so the
// caller can score it (stackkit_net/hybrid.py). The search is the engine's own: searchDepth2,
// sortPossibilitiesDesc and the LOCK_POSITION_REPEAT_CAP selection of
// getLockValueLookupFromPossibilities, then for each selected pair the playouts of
// getPlayoutScore (same canonical sequences). playSequence is copied below with one change:
// a normal end (last playout move, no killscreen transition) records the leaf. Moves inside a
// playout never depend on the leaf score. Deaths (deathCoef), the into-killscreen early
// evaluations and perfect-play mode keep StackRabbit's own score.
//
// Reads one pipe string per stdin line (the 10-field format of label_batch; dasCharge must be
// -1, pruningBreadth > 0, playoutCount and playoutLength > 0). Writes one JSON line per input:
//   {"order":[keys in the engine's map order],
//    "pairs":[[key, immediateReward or fixed value, played 0/1], ...]   (sorted pair order),
//    "n": playouts per played pair,
//    "s":[per playout of the played pairs, in order: fixed score, or null for a leaf],
//    "reward":[per leaf: accumulated playout reward], "fe":[per leaf: StackRabbit's fastEval],
//    "meta":[per leaf: level, lines, nextPiece, cleared, y],      (flat, before the last move)
//    "rows":[per leaf: 20 rows before, 20 rows after clear, 4 piece rows from y],   (flat)
//    "ms": search time}
// Rows are 10-bit ints (bit 9 = column 0, row 0 = top), as in afterstates.cpp. A pair's rating is
// immediateReward + mean over its playouts of (fixed score, or reward + leaf score); a key's
// rating is the max over its pairs; unplayed pairs carry the fixed deathCoef. "pairs" is empty
// when the current piece has no legal placement. Floats are printed with 9 significant digits,
// so they round-trip to the engine's float32 values. On a bad line: {"error":"..."}.
//
// Build (scripts/build_engine.py does this):
//   g++ -O2 -std=c++17 -pthread -I<StackRabbit>/src hybrid_lookup.cpp -o hybrid_lookup

#include "backend/main.cpp"
#include <chrono>
#include <iostream>
#include <sstream>
#include <string>

struct Out {
  std::string s, reward, fe, meta, rows;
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

// playSequence (playout.cpp) without tracking/logging; the normal end appends a leaf to `out`
// and the other ends append their fixed score.
static void leafSequence(GameState gameState, const PieceRangeContext pieceRangeContextLookup[3],
                         const int *pieceSequence, int playoutLength, int nextPieceIndex,
                         AggressionLevel aggressionLevel, AiMode originalAiMode, Out &out) {
  if (originalAiMode != LINEOUT && getAiMode(gameState, pieceRangeContextLookup) == LINEOUT) {
    GameState preKillscreenState = gameState;
    preKillscreenState.level = 28;
    preKillscreenState.lines = std::min(gameState.lines, 226);
    EvalContext contextRaw = getEvalContext(preKillscreenState, pieceRangeContextLookup,
                                            /* useTestWeights= */ false, aggressionLevel);
    contextRaw.aiMode = originalAiMode;
    contextRaw.weights = getWeights(originalAiMode, /* useTestWeights= */ false, aggressionLevel);
    contextRaw.shouldRewardLineClears = false;
    num(out.s, fastEval(gameState, gameState, NO_PLACEMENT, &contextRaw));
    return;
  }

  float totalReward = 0;
  for (int i = 0; i < playoutLength; i++) {
    const EvalContext evalContextRaw = getEvalContext(gameState, pieceRangeContextLookup,
                                                      /* useTestWeights= */ false, aggressionLevel);
    const EvalContext *evalContext = &evalContextRaw;
    FastEvalWeights weights =
        getWeights(evalContext->aiMode, /* useTestWeights= */ false, aggressionLevel);
    std::vector<LockPlacement> lockPlacements;
    const Piece *piece = &PIECE_LIST[pieceSequence[i]];
    fastMoveSearch(gameState, piece, evalContext->pieceRangeContext.inputFrameTimeline,
                   lockPlacements);
    if (lockPlacements.size() == 0) {
      num(out.s, weights.deathCoef);
      return;
    }
    LockPlacement bestMove = pickLockPlacement(gameState, evalContext, lockPlacements);
    GameState nextState = advanceGameState(gameState, bestMove, evalContext);
    const bool reachedKillscreenLineout =
        originalAiMode != LINEOUT && getAiMode(nextState, pieceRangeContextLookup) == LINEOUT;

    if (i == playoutLength - 1 || reachedKillscreenLineout) {
      if (SHOULD_PLAY_PERFECT) {
        num(out.s, evalForPerfectPlay(gameState, nextState, bestMove, evalContext));
        return;
      }
      EvalContext contextRaw = *evalContext;
      if (contextRaw.aiMode != originalAiMode) {
        contextRaw.aiMode = originalAiMode;
        contextRaw.weights =
            getWeights(originalAiMode, /* useTestWeights= */ false, aggressionLevel);
        contextRaw.shouldRewardLineClears = (originalAiMode == LINEOUT);
        nextState = advanceGameState(gameState, bestMove, &contextRaw);
      }
      float evalScore = fastEval(gameState, nextState, bestMove, &contextRaw);
      if (reachedKillscreenLineout) {
        num(out.s, totalReward + evalScore);
        return;
      }
      out.s += "null,";
      num(out.reward, totalReward);
      num(out.fe, evalScore);
      ints(out.meta, {gameState.level, gameState.lines, nextPieceIndex,
                      nextState.lines - gameState.lines, bestMove.y});
      for (int r = 0; r < 20; r++)
        ints(out.rows, {(int)(gameState.board[r] & FULL_ROW)});
      for (int r = 0; r < 20; r++)
        ints(out.rows, {(int)(nextState.board[r] & FULL_ROW)});
      for (int k = 0; k < 4; k++)
        ints(out.rows,
             {(int)(SHIFTBY(piece->rowsByRotation[bestMove.rotationIndex][k], bestMove.x)
                    & FULL_ROW)});
      return;
    }

    int oldLines = gameState.lines;
    gameState = nextState;
    if (SHOULD_PLAY_PERFECT) {
      if ((gameState.lines - oldLines) % 4 != 0) {
        num(out.s, 0);
        return;
      }
    } else {
      FastEvalWeights rewardWeights =
          getWeights(originalAiMode, /* useTestWeights= */ false, aggressionLevel);
      int shouldRewardClears = (originalAiMode == LINEOUT);
      totalReward += getLineClearFactor(gameState.lines - oldLines, rewardWeights,
                                        shouldRewardClears, oldLines, evalContext->lineoutAt29);
    }
  }
}

static std::string jsonList(std::string s) {
  if (!s.empty())
    s.pop_back();
  return "[" + s + "]";
}

static std::string run(const std::string &line) {
  std::vector<std::string> f;
  std::stringstream ss(line.size() > 201 ? line.substr(201) : "");
  for (std::string x; std::getline(ss, x, '|');)
    f.push_back(x);
  bool ok = line.size() > 201 && line[200] == '|' && f.size() == 10
            && line.find_first_not_of("01") == 200 && f[2].size() == 1 && f[3].size() == 1
            && f[2][0] >= '0' && f[2][0] <= '6' && f[3][0] >= '0' && f[3][0] <= '6'
            && !f[4].empty() && f[4].find_first_not_of("X.") == std::string::npos
            && f[9] == "-1";
  if (!ok)
    return "{\"error\":\"expected board|level|lines|cur|next|timeline|playouts|length|breadth|"
           "aggression|-1|\"}";
  const int level = std::stoi(f[0]), lines = std::stoi(f[1]);
  const int playoutCount = std::stoi(f[5]), playoutLength = std::stoi(f[6]);
  const int breadth = std::stoi(f[7]);
  const AggressionLevel aggression = f[8] == "safe"    ? SAFE
                                     : f[8] == "aggro" ? AGGRO
                                     : f[8] == "hyper" ? HYPER
                                                       : (AggressionLevel)-1;
  if (aggression == (AggressionLevel)-1 || playoutCount <= 0 || breadth <= 0
      || playoutLength <= 0 || playoutLength >= SEQUENCE_LENGTH)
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
  const PieceRangeContext ranges[4] = {
      getPieceRangeContext(tl, 1, true), getPieceRangeContext(tl, 1, false),
      getPieceRangeContext(tl, 2, false), getPieceRangeContext(tl, 3, false)};
  const EvalContext context = getEvalContext(state, ranges, false, aggression);
  holes = updateSurfaceAndHoles(state.surfaceArray, state.board,
                                context.countWellHoles ? -1 : context.wellColumn,
                                context.aiMode == DIG);
  state.numTrueHoles = holes.first;
  state.numPartialHoles = holes.second;

  std::vector<Possibility> possibilities;
  searchDepth2(state, cur, next, -1, -1, context.pieceRangeContext.inputFrameTimeline, &context,
               possibilities);

  // getLockValueLookupFromPossibilities' selection, and its map's insertion sequence (so "order"
  // is the iteration order of the engine's own map).
  std::unordered_map<std::string, float> lockValueMap;
  std::unordered_map<std::string, int> lockValueRepeatMap;
  // getPlayoutScore's sequence choice (firstPieceIndex = the next piece, no offset).
  const int n = std::min(playoutCount, CANONICAL_SEQUENCE_BATCH_SIZE);
  const bool exhaustive = (n == 7 && playoutLength == 1) || (n == 49 && playoutLength == 2)
                          || (n == 343 && playoutLength == 3) || (n == 2401 && playoutLength == 4);
  const int stride = exhaustive ? EXHAUSTIVE_SEQUENCE_LENGTH : SEQUENCE_LENGTH;
  const int *sequences =
      exhaustive ? exhaustivePieceSequences : canonicalPieceSequencesForLastPiece[next->index];
  Out out;
  std::string pairs;
  int numPlayedOut = 0;
  for (const Possibility *p : sortPossibilitiesDesc(possibilities)) {
    const std::string key = encodeLockPosition(p->firstPlacement);
    const bool play =
        numPlayedOut < breadth && lockValueRepeatMap[key] < LOCK_POSITION_REPEAT_CAP;
    lockValueRepeatMap[key] += 1;
    if (lockValueMap.count(key) == 0)
      lockValueMap[key] = 0;
    pairs += "[\"" + key + "\",";
    num(pairs, play ? p->immediateReward
                    : (SHOULD_PLAY_PERFECT ? 0 : context.weights.deathCoef));
    pairs += play ? "1]," : "0],";
    if (!play)
      continue;
    numPlayedOut++;
    for (int i = 0; i < n; i++) {
      const int *seq = sequences + i * stride;
      leafSequence(p->resultingState, ranges, seq, playoutLength,
                   playoutLength < stride ? seq[playoutLength] : -1, context.aggressionLevel,
                   context.aiMode, out);
    }
  }
  std::string order;
  for (const auto &kv : lockValueMap)
    order += "\"" + kv.first + "\",";
  return "{\"order\":" + jsonList(order) + ",\"pairs\":" + jsonList(pairs) + ",\"n\":"
         + std::to_string(n) + ",\"s\":" + jsonList(out.s) + ",\"reward\":" + jsonList(out.reward)
         + ",\"fe\":" + jsonList(out.fe) + ",\"meta\":" + jsonList(out.meta) + ",\"rows\":"
         + jsonList(out.rows);
}

int main() {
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
