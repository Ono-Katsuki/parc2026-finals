#!/bin/zsh
# ★ 11/10 速さ倍率 PARC_SPD の手元確認(ユーザーの指示)。π T2 r3t2m4 41k。
#   採点の time 項と jerk 項の釣り合いは非公開 → LB で測る前に、成功が崩れないか・各項がどれだけ動くかを Mac で見る。
#   (1) LB と同じ 8 課題(配布 T2_TASKS.csv)を 平均化 + s0.8 と 平均化 + s1.0 で (2) 30 課題を素 + s0.8 / s1.15 で(素の s1.0 は res_r3t2m4c41000)。
#   T3 の s0 チェーンの評価が終わってから始める(メモリ)。記録 records/2026-10-30/r3x.md。
set -uo pipefail
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
for n in $(seq 1 240); do grep -q DL_SPD_DONE $D/dl_spd.log 2>/dev/null && break; sleep 30; done
[ "$(stat -f %z $D/policy/model.safetensors 2>/dev/null)" = 9354050752 ] || { echo "★ 重みが無い/大きさが違う"; exit 1; }
for n in $(seq 1 240); do grep -q S0_DONE work/t3lite/s0.out 2>/dev/null && break; kill -0 75754 2>/dev/null || break; sleep 30; done
echo "$(date '+%H:%M') 開始"
run() { # 名前 課題表 本数 TE SPD
  MEMG_TASKS=$2 MEMG_N=$3 MEMG_MIN=$3 MEMG_TE=$4 MEMG_SPD=$5 MEMG_REC_JOINT=1 caffeinate -i zsh $R/mac_memg.sh $1 $D/policy 2>&1 | tail -2; }
run spdT2lb_te_s08 $D/t2_lb8.txt 8 10 0.8
run spdT2lb_te_s10 $D/t2_lb8.txt 8 10 1
$PY $D/spd_cmp.py $R/res_spdT2lb_te_s08 $R/res_spdT2lb_te_s10
echo SPD_LB8_DONE
run spdT2_pl_s08 $D/t2_spd30.txt 30 0 0.8
$PY $D/spd_cmp.py $R/res_spdT2_pl_s08 $R/res_r3t2m4c41000
run spdT2_pl_s115 $D/t2_spd30.txt 30 0 1.15
$PY $D/spd_cmp.py $R/res_spdT2_pl_s115 $R/res_r3t2m4c41000
echo SPD_ALL_DONE
