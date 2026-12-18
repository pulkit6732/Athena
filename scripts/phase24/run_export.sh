#!/bin/bash
# Phase 24: write the v5 weights into candidates/stage1_v070_desc (p24_export.py checks numpy/scikit-learn parity first).
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P24_EXPORT_FAILED: cannot cd"; exit 1; }
PYTHONWARNINGS=ignore /root/apctt-env/base/bin/python -u scripts/phase24/p24_export.py /root/p23/4b /root/p23 /root/p24/4b /root/p24 \
  || { echo "P24_EXPORT_FAILED: p24_export.py exited $?"; exit 1; }
echo P24_EXPORT_DONE
