#!/usr/bin/env bash
cd "$(dirname "$0")/../.." || exit 1
run(){ echo "=== $(date -Iseconds) $*"; python src/paper4/analyze_p4.py "$@" || echo "FAILED: $*"; }
run                                   # primary: LR, keep-3-of-5 30 fps
run --model rf                        # S4
run --exclude-s2                      # S2
run --seq01                           # S5
run --koa-nm-50fps                    # S3
run --variant native                  # S1
echo "=== $(date -Iseconds) P4 STATS ALL DONE"
