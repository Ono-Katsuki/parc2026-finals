#!/bin/zsh
# 10/19 夜 R3 の T3 手本の本生成(先生 x、見た目の変種を毎回 3 つ重ねる、離すまで、他場面の借用あり)。
#   基準測定(U55_DONE)と学習用 init(U55_TRAIN_INIT_DONE)が両方終わってから(policy server と同居させない = スワップで遅くなる)
#   A) 合成の組み合わせ 単独+対(work/t3_combo_gen、init は work/t3_combo_init)→ work/pool_t3c1019   2 シャード
#   B) u55 の学習用(work/t3_train の u55、init は work/t3_u55_train_init = 物差しと別の土台)→ work/pool_t3u1019  2 シャード
#   B を学習に入れるか(物差しから外すか)はユーザー判断。作るだけなら物差しは汚れない
cd ~/dev/PARC2026_pre
until grep -q U55_DONE work/logs/r3_u55_prep.out 2>/dev/null && grep -q U55_TRAIN_INIT_DONE work/logs/r3_u55_train_init.out 2>/dev/null; do sleep 60; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 MAGICK_HOME=/opt/homebrew
echo "$(date '+%m/%d %H:%M') 生成開始"
NAMES=$(grep -v '^#' work/evalcfg/t3_u55.txt | grep -v '^$' | paste -sd'|' -)
for i in 0 1; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_combo_gen --exclude-bench /nonexistent --mech A --inits 12 --vis --vis-force \
    --init-dir work/t3_combo_init --seed $((5100+i)) --shard $i/2 --out work/pool_t3c1019 > work/logs/t3c1019_$i.log 2>&1 &
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --exclude-bench /nonexistent --mech "A|C|D|E" --inits 12 --vis --vis-force \
    --init-dir work/t3_u55_train_init --seed $((5200+i)) --shard $i/2 --out work/pool_t3u1019 > work/logs/t3u1019_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') GEN1019_DONE 組み合わせ $(ls work/pool_t3c1019/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / u55 $(ls work/pool_t3u1019/*.npz 2>/dev/null | wc -l | tr -d ' ') 本"
