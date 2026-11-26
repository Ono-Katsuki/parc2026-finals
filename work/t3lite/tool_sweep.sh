#!/bin/zsh
# ★ 11/04 道具の手の設定を本当の位置で振る(Mac・GPU なし)。u40 は選ぶのに使う物差し → 残した設定は cond3 でも確かめる
cd ~/dev/PARC2026_pre
(TOOL_PORT=8722 zsh work/t3lite/tool_run.sh dz0 --grasp-dz 0.0 > work/t3lite/tool_dz0.log 2>&1) &
(TOOL_PORT=8723 zsh work/t3lite/tool_run.sh dz4 --grasp-dz 0.04 > work/t3lite/tool_dz4.log 2>&1) &
(TOOL_PORT=8724 zsh work/t3lite/tool_run.sh h15 --hover 0.15 > work/t3lite/tool_h15.log 2>&1) &
wait; echo SWEEP_DONE
