#!/bin/zsh
# 自己ロールアウト収集(単独クライアント)。policy_server は状態を持つ(_chunk/_blend/reset)ので 1 サーバ 1 クライアント。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
C="PARC_FIN=$HOME/dev/PARC2026_final ./venv/bin/python work/collect_self_t3.py --server-url http://127.0.0.1:8037"
eval $C --tasks red_mug,two_mugs,yellow_book --start-init 0 --inits 25 --eps-per-init 12 --jitter 0.03 --seed 1 --out work/pool_t3_self --resume
for r in "2 1" "8 3" "20 1" "23 1"; do set -- ${=r}
  eval $C --tasks alphabet_soup --start-init $1 --inits $2 --eps-per-init 12 --jitter 0.02 --seed 5 --out work/pool_t3_self_soup --resume
done
echo "=== 収集終了 $(date '+%m/%d %H:%M') ==="
