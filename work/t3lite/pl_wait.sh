#!/bin/zsh
# T2 のやり直し(sim 4 本)が終わってから狙いの点の測定を始める(同居させない)
cd ~/dev/PARC2026_pre || exit 1
until grep -q RT_POOL_DONE work/t2eval/pte/rt/t2e.out 2>/dev/null; do sleep 60; done
exec work/t3lite/e2eq_pl.sh
