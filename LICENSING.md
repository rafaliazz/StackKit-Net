# Licensing

## StackRabbit

StackKit-Net uses [StackRabbit](https://github.com/GregoryCannon/StackRabbit) by Gregory Cannon
as an external tool: `scripts/build_engine.py` clones it at a pinned commit outside this
repository and builds it. This repository does not contain StackRabbit's source.
`engine_drivers/` holds code derived from StackRabbit (currently `label_batch.cpp`, a batch
driver compiled against its backend), and each such file carries the notice below.

**Basis: pending.** StackRabbit declares `"license": "ISC"` in its `package.json` but has no
LICENSE file. We asked the author to confirm in
[issue #45](https://github.com/GregoryCannon/StackRabbit/issues/45) (posted 2026-11-24).

- If the author answers, that answer applies and is recorded here.
- If there is no reply by **2026-12-08**, we proceed under the declared ISC licence, keeping the
  copyright and permission notice below in every derived file and in anything published.
- If the author declines, nothing derived from StackRabbit is published and the work stays
  local research.

Until the basis is settled the repository stays private and nothing is published: no patches,
labels, datasets or weights.

### StackRabbit notice (ISC, as declared in its package.json)

```
Copyright (c) Gregory Cannon

Permission to use, copy, modify, and/or distribute this software for any purpose with or
without fee is hereby granted, provided that the above copyright notice and this permission
notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE
AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```
