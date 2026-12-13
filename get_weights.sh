#!/usr/bin/env bash
# Downloads model weights into ./weights (checksums verified). Same as: badminton-analytics weights --dir weights
set -e
cd "$(dirname "$0")"
python -m badminton_analytics.cli weights --dir weights
ls -la weights
