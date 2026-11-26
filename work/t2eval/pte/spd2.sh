#!/bin/zsh
# ★ 11/10 18:00 ユーザーの指示→ 素の s1.15 は 30 課題で 25 対 25(step −6%・jerk +34%)。平均化 + s1.15 を LB の 8 課題で確かめる(相手は res_spdT2lb_te_s10 の 8/8)。
set -uo pipefail
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
rm -f $D/dl_spd.log
HF_HUB_DISABLE_XET=1 $PY $D/hf_zip_policy.py pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip $D/policy > $D/dl_spd.log 2>&1
grep -q ZIP_POLICY_DONE $D/dl_spd.log && [ "$(stat -f %z $D/policy/model.safetensors 2>/dev/null)" = 9354050752 ] || { echo "★ 重みの取り出しに失敗"; exit 1; }
echo "$(date '+%H:%M') 取り出し済み → 測る"
MEMG_TASKS=$D/t2_lb8.txt MEMG_N=8 MEMG_MIN=8 MEMG_TE=10 MEMG_SPD=1.15 MEMG_REC_JOINT=1 caffeinate -i zsh $R/mac_memg.sh spdT2lb_te_s115 $D/policy 2>&1 | tail -2
$PY $D/spd_cmp.py $R/res_spdT2lb_te_s115 $R/res_spdT2lb_te_s10
echo SPD2_DONE
