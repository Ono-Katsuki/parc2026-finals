#!/bin/zsh
# ★ 11/12 補正器の手本: 公式の配布 4 課題 × 公式 init 10〜49(物差し o の 0〜9 は使わない)。公式の置き方(横倒しのスープ缶・棚の上の本)を初めて学習に入れる
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; F=$HOME/dev/PARC2026_final/compe/t3/assets; L=work/t2eval/.mac_busy
[ -e $L ] && { echo "ロック中 $(cat $L)"; exit 1; }; echo "perc7_collect $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 GOFS=1 WIDEW=.0396
for sd in 41 42; do
  P=(); for k in 0 1 2 3; do caffeinate -i $PY work/t3lite/refine_collect.py --tasks $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --init-lo 10 --init-n 40 --out $D/o1 --eps 40 --seed $sd --miss .15 --shard $k/4 > $D/co1_${sd}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  [ "$(cat $D/co1_${sd}_?.log | grep -c COLLECT_DONE)" = 4 ] || { echo "収集が完走せず停止 o1 $sd"; rm -f $L; exit 1; }
  echo "$(date '+%H:%M') o1 seed $sd $(ls $D/o1 | wc -l) 本"
done
rm -f $L; echo PERC7_COLLECT_DONE
