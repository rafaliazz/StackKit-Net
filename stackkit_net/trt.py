"""TensorRT engines of the exported networks (stackkit_net.export ONNX files), run on torch CUDA
tensors on a stream of its own (no other GPU memory package).

Engines are built once per (ONNX file hash, precision, max batch, TensorRT version) with a dynamic
batch profile and cached in $STACKKIT_TRT_CACHE (default runs/trt-cache, outside git). FP32 builds
have TF32 off, so the rollout's first layer (quantized weights, 0/1 inputs) sums exactly.

TensorRT itself: the tensorrt-cu13-bindings wheel in the venv; its DLLs (nvinfer_10,
nvonnxparser_10) from $STACKKIT_TRT_LIBS (a folder, e.g. the extracted tensorrt_cu13_libs wheel)
or the tensorrt_libs package; CUDA runtime DLLs from torch's lib folder.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import torch

_trt = None


def tensorrt():
    """The tensorrt module (imported once, with the DLL folders on the search path)."""
    global _trt
    if _trt is None:
        dirs = [Path(torch.__file__).parent / "lib"]
        if os.environ.get("STACKKIT_TRT_LIBS"):
            dirs.insert(0, Path(os.environ["STACKKIT_TRT_LIBS"]))
        for d in dirs:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]
        import tensorrt_bindings as trt

        trt.logger = trt.Logger(trt.Logger.WARNING)  # one logger: TensorRT keeps the first
        _trt = trt
    return _trt


def available() -> bool:
    try:
        tensorrt()
    except (ImportError, OSError, FileNotFoundError):
        return False
    return torch.cuda.is_available()


def cache_dir() -> Path:
    env = os.environ.get("STACKKIT_TRT_CACHE")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "runs" / "trt-cache"


DTYPES = {"FLOAT": torch.float32, "INT64": torch.int64, "INT32": torch.int32, "HALF": torch.float16}


class TrtNet:
    """An ONNX network as a TensorRT engine: call with torch tensors (inputs in ONNX order, batch
    first), get the outputs (one tensor, or a tuple) on the GPU. Batches above `max_batch` run in
    chunks. Thread-safe (one execution context behind a lock)."""

    def __init__(self, onnx, max_batch: int, fp16: bool = False):
        trt = tensorrt()
        self.max_batch, self.lock, self.stream = max_batch, threading.Lock(), torch.cuda.Stream()
        data = Path(onnx).read_bytes()
        tag = f"{hashlib.sha256(data).hexdigest()[:16]}-{'fp16' if fp16 else 'fp32'}-{max_batch}"
        path = cache_dir() / f"{Path(onnx).stem}-{tag}-trt{trt.__version__}.engine"
        logger = trt.logger
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(self._build(trt, logger, data, fp16))
            tmp.replace(path)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = trt.TensorIOMode.INPUT
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == mode]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) != mode]
        self.out_dtype = {n: DTYPES[self.engine.get_tensor_dtype(n).name] for n in self.outputs}
        self.in_dtype = {n: DTYPES[self.engine.get_tensor_dtype(n).name] for n in self.inputs}

    def _build(self, trt, logger, data: bytes, fp16: bool) -> bytes:
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(data):
            raise RuntimeError(
                "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            )
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            t = network.get_input(i)
            rest = tuple(t.shape)[1:]
            profile.set_shape(t.name, (1, *rest), (self.max_batch, *rest), (self.max_batch, *rest))
        config.add_optimization_profile(profile)
        blob = builder.build_serialized_network(network, config)
        if blob is None:
            raise RuntimeError("TensorRT engine build failed")
        return bytes(blob)

    @torch.inference_mode()
    def __call__(self, *xs: torch.Tensor):
        n = len(xs[0])
        outs = {o: [] for o in self.outputs}
        with self.lock:
            # the caller's work (on the default stream) first; every thread shares that stream
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for a in range(0, n, self.max_batch):
                    part = [x[a : a + self.max_batch].to("cuda", self.in_dtype[k]).contiguous()
                            for k, x in zip(self.inputs, xs, strict=True)]  # fmt: skip
                    m = len(part[0])
                    for k, x in zip(self.inputs, part, strict=True):
                        self.context.set_input_shape(k, tuple(x.shape))
                        self.context.set_tensor_address(k, x.data_ptr())
                    for k in self.outputs:
                        shape = tuple(self.context.get_tensor_shape(k))
                        y = torch.empty((m, *shape[1:]), dtype=self.out_dtype[k], device="cuda")
                        self.context.set_tensor_address(k, y.data_ptr())
                        outs[k].append(y)
                    if not self.context.execute_async_v3(self.stream.cuda_stream):
                        raise RuntimeError("TensorRT execution failed")
                res = tuple(torch.cat(v) if len(v) > 1 else v[0] for v in outs.values())
            self.stream.synchronize()  # outputs ready for any stream; inputs free to go
        return res[0] if len(res) == 1 else res
