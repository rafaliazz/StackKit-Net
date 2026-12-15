"""Exports of the own-search networks for in-process inference (ONNX Runtime in own_search.cpp)
and as plain weights (safetensors with a manifest).

- Rollout (`own-rollout nnue 2/3/4` file) -> ONNX: inputs `cells` float32 [N, 200] (0/1, row-major,
  row 0 = top) and `idx` int64 [N, n_extras] (the active non-cell inputs, own_search.cpp
  v3Inputs order); output `score` float32 [N]. The first layer uses the driver's int16-quantized
  weights (as float), so in float32 its sums are exact.
- Policy/value net (stage-1 Net checkpoint) -> ONNX: inputs `boards` float32 [N, 1, 20, 10], `feats`
  float32 [N, 18] (model.candidate_features), `dt` float32 [N, 9] (raw D-T features); outputs
  `logit` [N] and `value` [N] (rating scale).
- safetensors: the format (8-byte little-endian header length, JSON header, raw little-endian
  data) written and read here, without the safetensors package.

Usage: python -m stackkit_net.export OUTDIR --rollout FILE --net CKPT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stackkit_net.nn import model as M
from stackkit_net.own_search import NNUE2_IN, NNUE3_IN, load_nnue2

DTYPES = {"F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32, "F16": np.float16}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


def save_safetensors(tensors: dict[str, np.ndarray], path, metadata: dict | None = None) -> None:
    header, offset, blobs = {}, 0, []
    for name, a in tensors.items():
        a = np.ascontiguousarray(a)
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": NAMES[a.dtype],
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        blobs.append(b)
        offset += len(b)
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def load_safetensors(path) -> tuple[dict[str, np.ndarray], dict]:
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    meta = header.pop("__metadata__", {})
    data = raw[8 + n :]
    out = {}
    for name, h in header.items():
        a, b = h["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype=DTYPES[h["dtype"]]).reshape(h["shape"]).copy()
    return out, meta


class RolloutGraph(nn.Module):
    """The driver's rollout network on (cells, idx): multi-hot input, first layer, ReLU, middle,
    output; weights from the file (first layer as the driver's quantized values)."""

    def __init__(self, path):
        super().__init__()
        net = load_nnue2(path)
        self.n_in = NNUE2_IN if net["version"] == 2 else NNUE3_IN + len(net["tap"])
        self.tap = net["tap"]  # v4: timeline lengths of its tap-speed inputs (idx's last column)

        def f(a):
            return nn.Parameter(torch.as_tensor(np.asarray(a, np.float32)), requires_grad=False)

        self.w1, self.b1 = f(net["w1"]), f(net["b1"])
        self.h2 = net["h2"]
        if self.h2:
            self.w2, self.b2 = f(net["w2"].T), f(net["b2"])
        self.wo, self.bo = f(net["wo"]), f(np.float32(net["bo"]).reshape(1))
        self.meta = {k: net[k] for k in ("version", "h1", "h2", "qs", "tap")} | {
            "inputs": self.n_in
        }

    def forward(self, cells, idx):
        n = cells.shape[0]
        extra = torch.zeros(n, self.n_in - 200, dtype=cells.dtype).scatter(
            1, idx - 200, torch.ones_like(idx, dtype=cells.dtype)
        )
        x = torch.cat([cells, extra], 1)
        h = torch.relu(x @ self.w1 + self.b1)
        if self.h2:
            h = torch.relu(h @ self.w2 + self.b2)
        return h @ self.wo + self.bo


class PolicyValueGraph(nn.Module):
    """A stage-1 Net as (boards, feats, dt) -> (policy logit, expected value)."""

    def __init__(self, ckpt):
        super().__init__()
        self.net = M.load(ckpt, "cpu")
        if self.net.config.get("depth0"):
            raise ValueError("depth-0 input nets are not exported")

    def forward(self, boards, feats, dt):
        logit, vout, _ = self.net(boards, feats, dt)
        return logit, self.net.expected_value(vout)


def export_onnx(module: nn.Module, example: tuple, names_in, names_out, path) -> None:
    axes = {k: {0: "n"} for k in (*names_in, *names_out)}
    torch.onnx.export(module.eval(), example, str(path), dynamo=False,
                      input_names=list(names_in), output_names=list(names_out),
                      dynamic_axes=axes, opset_version=17)  # fmt: skip


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_all(out: Path, rollout, ckpt) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"files": {}}
    r = RolloutGraph(rollout)
    ex = (
        torch.zeros(4, 200),
        torch.full((4, 23 if r.n_in == NNUE2_IN else 51 + bool(r.tap)), 205, dtype=torch.long),
    )
    export_onnx(r, ex, ("cells", "idx"), ("score",), out / "rollout.onnx")
    tensors = {k: v.detach().numpy() for k, v in r.named_parameters()}
    save_safetensors(tensors, out / "rollout.safetensors", r.meta)
    manifest["rollout"] = {
        "source": str(rollout),
        "inputs": {"cells": "float32 [N, 200], 0/1 row-major, row 0 = top",
                   "idx": "int64 [N, k], active non-cell inputs (own_search.cpp v3Inputs order)"},
        "output": "score float32 [N]",
    } | {k: str(v) for k, v in r.meta.items()}  # fmt: skip
    pv = PolicyValueGraph(ckpt)
    ex = (torch.zeros(4, 1, 20, 10), torch.zeros(4, M.N_FEAT), torch.zeros(4, M.N_DT))
    export_onnx(pv, ex, ("boards", "feats", "dt"), ("logit", "value"), out / "policy_value.onnx")
    save_safetensors({k: v.detach().numpy() for k, v in pv.net.state_dict().items()
                      if v.dtype.is_floating_point}, out / "policy_value.safetensors",
                     {"arch": "net", "config": json.dumps(pv.net.config)})  # fmt: skip
    manifest["policy_value"] = {
        "source": str(ckpt),
        "config": pv.net.config,
        "inputs": {"boards": "float32 [N, 1, 20, 10] afterstate cells",
                   "feats": f"float32 [N, {M.N_FEAT}] model.candidate_features",
                   "dt": "float32 [N, 9] raw D-T features (pack.DT_NAMES order)"},
        "outputs": "logit [N], value [N] (rating scale)",
    }  # fmt: skip
    for f in sorted(out.glob("*.onnx")) + sorted(out.glob("*.safetensors")):
        manifest["files"][f.name] = sha256(f)
    manifest["format_version"] = 1
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--rollout", type=Path, required=True)
    ap.add_argument("--net", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(export_all(a.out, a.rollout, a.net)["files"], indent=1))


if __name__ == "__main__":
    main()
