#!/bin/zsh
# ★ 11/10 18:45 回転だけ 0.8 倍(並進は等倍)。s0.8 で回転の経路長が −10〜16% だった → 時間を延ばさず回転の項だけ動かせるか・成功が保てるか。素・30 課題(相手 res_r3t2m4c41000 の 25/30)。
set -uo pipefail
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
[ "$(stat -f %z $D/policy/model.safetensors 2>/dev/null)" = 9354050752 ] || { echo "★ 重みが無い"; exit 1; }
MEMG_TASKS=$D/t2_spd30.txt MEMG_N=30 MEMG_MIN=30 MEMG_TE=0 MEMG_SPD=1 MEMG_SPDR=0.8 MEMG_REC_JOINT=1 caffeinate -i zsh $R/mac_memg.sh spdT2_pl_r08 $D/policy 2>&1 | tail -2
$PY $D/spd_cmp.py $R/res_spdT2_pl_r08 $R/res_r3t2m4c41000
echo SPD3_DONE
