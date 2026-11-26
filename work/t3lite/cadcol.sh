#!/bin/zsh
# ★ 11/12 補正器の手本: 仕切り箱(caddy)の本 10 課題 × 学習用 init(work/t3_gtr_init_c2、物差し init_c とは別)。先生が手首を本に対して 90° に回して上端を掴む(YAWC)。
#   補正器は仕切りに沈んだ本・回った手首の画面を見たことが無く、掴む点を 9〜12cm 高く読んでいた(提出の形 2/74)。軽い sim 3 本(DINO なし)。
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; PY=./venv/bin/python; D=work/t3lite/refd; O=$D/cad1
until grep -q CADDY_GEN_DONE ${1:?生成のログ} 2>/dev/null; do sleep 20; done
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 GOFS=1 WIDEW=.0396 MOVEOPEN=1 OPENDESC=1 STALLOPEN=1 CARRYH=.22 YAWC=1 BOOKYC=90 BOOKZ=.085 GOFSZ=.085
for sd in ${=2:-51 52}; do
  [ "$(df -g ~ | tail -1 | awk '{print $4}')" -ge 5 ] || { echo "ディスク不足で停止"; exit 1; }
  P=(); for k in 0 1 2; do caffeinate -i $PY work/t3lite/refine_collect.py --tasks work/t3lite/cad_bddl --init-dir work/t3_gtr_init_c2 --out $O --eps 40 --seed $sd --miss .15 --shard $k/3 > $D/ccad_${sd}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  [ "$(cat $D/ccad_${sd}_?.log | grep -c COLLECT_DONE)" = 3 ] || { echo "収集が完走せず停止 cad1 $sd"; exit 1; }
  echo "$(date '+%H:%M') cad1 seed $sd $(ls $O | wc -l | tr -d ' ') 本 成功 $(cat $D/ccad_${sd}_?.log | grep -c '成功 True') / $(cat $D/ccad_${sd}_?.log | grep -c '成功 ')"
done
echo CADCOL_DONE
