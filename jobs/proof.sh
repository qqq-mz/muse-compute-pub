#!/bin/bash
# Proof-of-life: record runner specs.
{
  echo "utc: $(date -u +%FT%TZ)"
  echo "hostname: $(hostname)"
  echo "cpus: $(nproc)"
  free -m
  df -h / | tail -1
  echo "python: $(python3 --version 2>&1)"
  python3 -c "import sys; print('py ok', sys.version_info[:2])"
  echo "arch: $(uname -m)"
} | tee results/specs.txt
