#!/bin/zsh
# 物の向きに合わせる
cd ~/dev/PARC2026_pre
(TOOL_PORT=8728 zsh work/t3lite/tool_run.sh y15 --hover 0.15 --yaw 1 > work/t3lite/tool_y15.log 2>&1) &
wait; echo SWEEP3_DONE
