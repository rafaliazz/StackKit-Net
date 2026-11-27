import pytest

from stackkit_net.engine import stamp_path


def pytest_collection_modifyitems(config, items):
    # Skip only when no engine is built; a stamp mismatch must fail loudly, not skip.
    if stamp_path().exists():
        return
    skip = pytest.mark.skip(reason=f"no engine build ({stamp_path()}); run scripts/build_engine.py")
    for item in items:
        if "engine" in item.keywords:
            item.add_marker(skip)
