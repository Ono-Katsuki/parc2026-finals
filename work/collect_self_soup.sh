#!/bin/zsh
# soup は成功する配置が 2,8,10,20,23 に固定(評価実測)。そこに絞って jitter 小さめで採る。低確率でも溜める(ユーザー方針)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
for r in "2 1" "8 3" "20 1" "23 1"; do
  set -- ${=r}
  PARC_FIN=$HOME/dev/PARC2026_final ./venv/bin/python work/collect_self_t3.py --server-url http://127.0.0.1:8037 \
    --tasks alphabet_soup --start-init $1 --inits $2 --eps-per-init 12 --jitter 0.02 --seed 5 --out work/pool_t3_self_soup --resume
done
echo "=== soup 収集終了 $(date '+%m/%d %H:%M') ==="
