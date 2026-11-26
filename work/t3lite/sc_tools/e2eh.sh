#!/bin/zsh
cd ~/dev/PARC2026_pre || exit 1
work/t3lite/e2en.sh h1n0:1:0 > work/t3lite/e2en_h.out 2>&1 < /dev/null || { echo "e2en 失敗"; exit 1; }
work/t3lite/e2egh.sh > work/t3lite/e2egh_h.out 2>&1 < /dev/null
echo "$(date +%H:%M) E2EH_DONE"
