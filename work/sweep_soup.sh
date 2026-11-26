#!/bin/zsh
# スープ←トレイ把持の実行パラメータ探索（姿勢は採取表 hp[0] に固定）
# 軸: 閉じ保持 HOLD / 全体速度 SPEED / 把持高さ DZ_OFF
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
setopt null_glob
for dz in 0 -0.010 -0.020; do
for h in 8 16 24; do
for sp in 0.35 0.18; do
  tag="h${h}_sp${sp}_dz${dz}"
  out="work/sweep_soup/$tag"
  [ -d "$out" ] && { echo "$tag skip"; continue; }
  PARC_POSE_SRC=harvest PARC_ONE_STRAT=1 PARC_HOLD=$h PARC_SPEED=$sp PARC_DZ_OFF=$dz \
    ./venv/bin/python work/make_t3_demos.py --bddl-dir work/t3_bal \
    --pattern rev_alphabet_soup_1__wooden_tray_1 --limit 0 --episodes 2 \
    --out "$out" > "work/sweep_soup/$tag.log" 2>&1
  n=$(find "$out" -name "*.npz" 2>/dev/null | wc -l | tr -d " ")
  echo "$tag npz=$n  $(grep -o '生成 [0-9/]* 本成功.*' work/sweep_soup/$tag.log | tail -1)"
done; done; done
echo "=== sweep 完了 ==="
