#!/bin/zsh
# 10/20 06:55 手伝い 0 の残り(6〜8 番目の 3 課題)を 1 課題ずつ 3 本で。元の u55 2 本が境目で止まって枠が空いた。
#   手伝い 0 は 5 番目(フライパンを棚の上、init 1 個)まで作って見張りが止める。出力は別の置き場(summary_{shard}.json が手伝いと衝突するため)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
echo "$(date '+%m/%d %H:%M') 手伝い 0 の残りを 3 本で開始"
NAMES=$(grep -v '^$' work/r3_gen_1020i_names.txt | paste -sd'|' -)
for i in 0 1 2; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --exclude-bench /nonexistent --mech "A|C|D|E" --inits 12 --vis --vis-force \
    --init-dir work/t3_u55_train_init --seed $((5220+i)) --shard $i/3 --out work/pool_t3u1020i > work/logs/t3u1020i_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') GEN1020I_DONE 手伝い 0 の残り $(ls work/pool_t3u1020i/*.npz 2>/dev/null | wc -l | tr -d ' ') 本"
