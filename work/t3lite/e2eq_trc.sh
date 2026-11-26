#!/bin/zsh
# 11/15 失敗の型を数える: LFRO 版で u40 → gtrh → 什器を軌跡つきで通す(止まったまま押し続ける型が何本あるか)
cd ~/dev/PARC2026_pre; export XENV="T3_LFR=.08 T3_LFRO=1" PARC_T3_TRACE=work/t3lite/fxh/trc_trace.jsonl
PFX=trc work/t3lite/e2eq_reg5.sh
