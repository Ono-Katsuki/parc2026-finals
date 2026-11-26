#!/bin/bash
# Track3 の逆方向デモを手続き的方策で量産する。
#   ★ MuJoCo は CPU なので、MPS を使う F18（貼り替え）と並行して回せる。
#   ★ 途中で止めても既存 npz は残り、再開すると続きから作れる。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
echo "=== T3 デモ量産 開始 $(date '+%m/%d %H:%M:%S') ==="
./venv/bin/python work/make_t3_demos.py --init-source bddl \
  --limit 433 --episodes 4 --out work/pool_t3
echo "=== 完了 $(date '+%m/%d %H:%M:%S') ==="
ls -1 work/pool_t3/*.npz 2>/dev/null | wc -l
