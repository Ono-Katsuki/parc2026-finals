#!/bin/zsh
# 11/15 夜 既定の提出形で公式 4 課題 × 3 を軌跡つきで(成功 1 本あたりの点が低い理由: step・jerk の山・止まっている区間を見る)
cd ~/dev/PARC2026_pre; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets
rm -f $S/fxh/offtr_trace.jsonl
PARC_T3_TRACE=$S/fxh/offtr_trace.jsonl $S/e2eqx.sh offtr work/t3sub_g $F/bddl_files/libero_t3 $F/init_files/libero_t3 3 8824 > $S/fxh/offtr.out 2>&1 < /dev/null; tail -2 $S/fxh/offtr.out | head -1
echo "$(date +%H:%M) OFFTR_DONE"
