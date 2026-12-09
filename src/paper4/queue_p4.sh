#!/usr/bin/env bash
cd "$(dirname "$0")/../.." || exit 1
for v in primary np2 native; do echo "=== $(date -Iseconds) START $v"; python src/paper4/run_mediapipe.py $v 2 || echo "FAILED $v"; echo "=== $(date -Iseconds) END $v"; done
echo "=== $(date -Iseconds) P4 QUEUE ALL DONE"
