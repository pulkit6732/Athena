#!/bin/bash
# Phase 23: summary-region text for every set (CPU only).
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || exit 1
P=/root/apctt-env/base/bin/python; G=candidates/stage1_v057_consensus; O=/root/p23
$P scripts/phase23/tp_text.py $G receipts/phase23/tp_train_protocol.json build/phase23/requests_train $O/text_train.json
$P scripts/phase23/tp_text.py $G receipts/phase23/tp_test_protocol.json build/phase23/requests_test $O/text_test.json
$P scripts/phase23/tp_text.py $G receipts/phase20/harness_s21.json build/phase21/full/harness_s21 $O/text_usgs.json --kind orig
$P scripts/phase23/tp_text.py $G receipts/phase20/batch_e_protocol.json build/phase20/requests_e $O/text_e.json
$P scripts/phase23/tp_text.py $G receipts/phase20/batch_f_protocol.json build/phase21/full/requests_f $O/text_f.json
