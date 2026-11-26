#!/bin/zsh
# 止まったら閉じる(空中で閉じない)
cd ~/dev/PARC2026_pre
(TOOL_PORT=8729 zsh work/t3lite/tool_run.sh s15 --hover 0.15 --down-n 60 > work/t3lite/tool_s15.log 2>&1) &
(TOOL_PORT=8730 zsh work/t3lite/tool_run.sh s15y --hover 0.15 --down-n 60 --yaw 1 > work/t3lite/tool_s15y.log 2>&1) &
(TOOL_PORT=8731 zsh work/t3lite/tool_run.sh s10 --hover 0.10 --down-n 60 > work/t3lite/tool_s10.log 2>&1) &
wait; echo SWEEP4_DONE
