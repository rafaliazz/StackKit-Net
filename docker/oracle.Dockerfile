# Linux build of StackRabbit's generate_oracle (and engine_drivers/oracle_reseed: the same on
# independent playout sequences) at the pinned commit (the MinGW build segfaults).
# Build from the repo root:  docker build -f docker/oracle.Dockerfile -t stackkit-oracle .
# Run positions with:         uv run python -m stackkit_net.engine.oracle IN.jsonl OUT.jsonl

FROM debian:stable-slim AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ git ca-certificates python3 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY stackkit_net/ stackkit_net/
COPY scripts/build_engine.py scripts/
COPY engine_drivers/ engine_drivers/
# Clones StackRabbit at the pinned commit into the container and builds with the same flags.
RUN STACKKIT_ENGINE_DIR=/engine PYTHONPATH=/repo python3 scripts/build_engine.py generate_oracle oracle_reseed

FROM debian:stable-slim
COPY --from=build /engine/build/generate_oracle /engine/build/oracle_reseed /usr/local/bin/
COPY --from=build /engine/build/stackkit_stamp.txt /opt/stackrabbit/
WORKDIR /work
