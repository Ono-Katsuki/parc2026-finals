#!/bin/zsh
# 10/19 u55 の 55 課題の「学習用」初期状態(種 0、12 本)。物差し(work/t3_u55_init、種 961)と同じ土台は --avoid-init-dir で外す。
#   手本に使うかどうか(物差しから外すか)はユーザー判断。作るだけなら物差しを汚さない
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
until grep -q "init 合成 終了" work/logs/r3_u55_prep.out 2>/dev/null; do sleep 30; done
TASKS=$(grep -v '^#' work/evalcfg/t3_u55.txt | grep -v '^$' | paste -sd, -)
echo "$(date '+%m/%d %H:%M') 学習用 init 開始"
nice -n 5 venv/bin/python work/make_init_synth.py --bddl-dir work/t3_train --base-dir work/t3x_base --base-fallback work/t3_pool_init \
  --human work/pool_human_l90l10 --out work/t3_u55_train_init --n 12 --tries 250 --seed 0 --avoid-init-dir work/t3_u55_init \
  --tasks "$TASKS" > work/logs/u55_train_init.log 2>&1
echo "$(date '+%m/%d %H:%M') U55_TRAIN_INIT_DONE $(ls work/t3_u55_train_init/*.pruned_init 2>/dev/null | wc -l | tr -d ' ') / 55"
