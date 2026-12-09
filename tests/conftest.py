import subprocess

import pytest

from stackkit_net.engine import stamp_path
from stackkit_net.engine.oracle import IMAGE


def docker_image_exists() -> bool:
    try:
        cmd = ["docker", "image", "inspect", IMAGE]
        return subprocess.run(cmd, capture_output=True).returncode == 0
    except OSError:
        return False


def pytest_collection_modifyitems(config, items):
    # Skip only when no engine is built; a stamp mismatch must fail loudly, not skip.
    skips = {}
    if not stamp_path().exists():
        reason = f"no engine build ({stamp_path()}); run scripts/build_engine.py"
        skips["engine"] = pytest.mark.skip(reason=reason)
    if any("physics" in item.keywords for item in items):
        from stackkit_net import physics

        if not physics.available():
            reason = f"no physics library ({physics._default_path()}); run scripts/build_engine.py"
            skips["physics"] = pytest.mark.skip(reason=reason)
    if any("trt" in item.keywords for item in items):
        from stackkit_net import trt

        if not trt.available():
            skips["trt"] = pytest.mark.skip(reason="no TensorRT or no CUDA")
    if any("docker" in item.keywords for item in items) and not docker_image_exists():
        reason = f"no Docker image {IMAGE}; docker build -f docker/oracle.Dockerfile -t {IMAGE} ."
        skips["docker"] = pytest.mark.skip(reason=reason)
    for item in items:
        for marker, skip in skips.items():
            if marker in item.keywords:
                item.add_marker(skip)
