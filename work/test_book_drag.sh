#!/bin/zsh
# スイープ完了を待ってから、本←棚天板の「ぶら下げ運び」を試す
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "sweep_soup.sh" > /dev/null; do sleep 60; done
echo "=== book drag 試験 開始 $(date '+%H:%M') ==="
PARC_DRAG=0.30 ./venv/bin/python work/make_t3_demos.py --bddl-dir work/t3_bal \
  --pattern wooden_two_layer_shelf_1_top_region --limit 0 --episodes 2 \
  --out work/sweep_book_drag
echo "=== 完了 npz=$(find work/sweep_book_drag -name '*.npz' 2>/dev/null | wc -l | tr -d ' ') ==="
