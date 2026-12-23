#!/bin/bash
# Copies the saved baseline weights. No training.
set -euo pipefail
mkdir -p /workspace/osfd/submission
cp "$(dirname "$0")"/baseline/*.npz /workspace/osfd/submission/
