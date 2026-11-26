#!/bin/zsh
# 置き場所の穴を直した測定で、上を通る高さを振る
cd ~/dev/PARC2026_pre
(TOOL_PORT=8725 zsh work/t3lite/tool_run.sh f10 --hover 0.10 > work/t3lite/tool_f10.log 2>&1) &
(TOOL_PORT=8726 zsh work/t3lite/tool_run.sh f15 --hover 0.15 > work/t3lite/tool_f15.log 2>&1) &
(TOOL_PORT=8727 zsh work/t3lite/tool_run.sh f20 --hover 0.20 > work/t3lite/tool_f20.log 2>&1) &
wait; echo SWEEP2_DONE
