#!/bin/zsh
# 10/17 探索(手元の指標だけで判断、ユーザーの指示): GROOVE を gvj(μ1 ε0.15)→ gvS(μ0.1 ε0.3)→ gvSS(μ0.03 ε0.5)と強めて
#   80 課題で成功は 2/2 のまま jerk が下がり続けた。同じ向きにもう一段: gvX(μ0.01 ε1.0)、損が出たら gvY(μ0.01 ε0.5)で戻す
cd ~/dev/PARC2026_pre
zsh work/te_full.sh gvX PARC_GROOVE=1 PARC_GV_MU=0.01 PARC_GV_EPS=1.0
zsh work/te_full.sh gvY PARC_GROOVE=1 PARC_GV_MU=0.01 PARC_GV_EPS=0.5
echo TE_Q31_DONE
