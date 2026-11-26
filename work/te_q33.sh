#!/bin/zsh
# 10/18 終点固定 + 途中のずれの上限(ε)を締める: gvP2(μ0.01 ε0.5 pin100)は最も滑らかだが衝突 15→18 = 途中の膨らみで当たったとみる
cd ~/dev/PARC2026_pre
zsh work/te_full.sh gvP3 PARC_GROOVE=1 PARC_GV_MU=0.01 PARC_GV_EPS=0.25 PARC_GV_ENDPIN=100
zsh work/te_full.sh gvP4 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.3 PARC_GV_ENDPIN=100
echo TE_Q33_DONE
