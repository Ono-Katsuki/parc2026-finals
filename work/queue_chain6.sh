#!/bin/zsh
# chain5(公式27/100)の完了を待って chain6: 同じプール(pool_official5, 2,867本)で step を 4,000→8,000 に倍増(step 軸の単独検証)。
# 学習が始まって π がメモリに乗ったら採取 C/D(jitter 0.04/0.06)を並走(学習中は sim 同居可・評価とは不可。chain 側が rh_official 完走を待つ)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
while pgrep -f "chain_pi_t3_official.sh|eval_t3_policy.py" > /dev/null; do sleep 60; done
echo "=== chain5 終了を確認 $(date '+%m/%d %H:%M') → chain6 開始 ==="
MINFILES=3 GATE_MAX=0.5 TAG=official6 DATA=work/pool_official5 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  nohup zsh work/chain_pi_t3_official.sh > work/chain6.log 2>&1 &
C6=$!
until grep -qE "sft\] [0-9]+/8000" work/t3_sft_official6.log 2>/dev/null; do
  kill -0 $C6 2>/dev/null || { echo "★ chain6 が学習前に終了"; tail -5 work/chain6.log; exit 1; }; sleep 30; done
echo "=== chain6 学習中を確認 → 採取 C/D 開始 $(date '+%m/%d %H:%M') ==="
G=work/pool_t3_official/grasp_poses_v2.json
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.04 --goal-jitter 0.5 --seed 33 --out work/pool_t3_official_v1c --grasp-json $G > work/rh_official_v1c.log 2>&1 &
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.06 --goal-jitter 0.5 --seed 44 --out work/pool_t3_official_v1d --grasp-json $G > work/rh_official_v1d.log 2>&1 &
wait
echo "=== 採取 C/D 終了 $(date '+%m/%d %H:%M') ==="
grep -h '"task"' work/rh_official_v1c.log work/rh_official_v1d.log | cut -c1-160
