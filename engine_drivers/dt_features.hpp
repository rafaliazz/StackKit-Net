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
// dt_features.hpp: rows of an engine board and the 9 D-T features of a placement
// (stackkit_net.data.pack.dt_features, same definitions), shared by own_search.cpp and
// physics.cpp. Include after backend/main.cpp.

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

