#!/bin/zsh
# 10/20 01:55 R3 の T3 手本の本生成(r3_gen_1019.sh の作り直し)。
#   変更は 1 点: TX_BLACK_REDRAW=6 = 照明の変種で reset 直後の正面が真っ黒(平均 < 3)なら解く前に引き直す。
#   1019 版は解いた後の門で捨てていた(本生成の先頭で成功 16 本中 4 本、台所の照明の変種 20 個中 4 個が最初から明るさ 0.0)。
#   1019 版の途中までの 18 本は work/pool_t3c1019 / work/pool_t3u1019 に残す(消さない。配合で使うかは後で決める)。
#   A) 合成の組み合わせ 単独+対(work/t3_combo_gen、init は work/t3_combo_init)→ work/pool_t3c1020   2 シャード
#   B) u55 の学習用(work/t3_train の u55、init は work/t3_u55_train_init = 物差しと別の土台)→ work/pool_t3u1020  2 シャード
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
echo "$(date '+%m/%d %H:%M') 生成開始"
NAMES=$(grep -v '^#' work/evalcfg/t3_u55.txt | grep -v '^$' | paste -sd'|' -)
for i in 0 1; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_combo_gen --exclude-bench /nonexistent --mech A --inits 12 --vis --vis-force \
    --init-dir work/t3_combo_init --seed $((5100+i)) --shard $i/2 --out work/pool_t3c1020 > work/logs/t3c1020_$i.log 2>&1 &
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --exclude-bench /nonexistent --mech "A|C|D|E" --inits 12 --vis --vis-force \
    --init-dir work/t3_u55_train_init --seed $((5200+i)) --shard $i/2 --out work/pool_t3u1020 > work/logs/t3u1020_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') GEN1020_DONE 組み合わせ $(ls work/pool_t3c1020/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / u55 $(ls work/pool_t3u1020/*.npz 2>/dev/null | wc -l | tr -d ' ') 本"
