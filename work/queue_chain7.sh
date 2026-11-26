#!/bin/zsh
# chain6 完了 → 判定 → 負けた方の checkpoint を削除(台帳) → 採取 v1c/v1d(2 sim 並走、学習なしの単独時間) → 束ね → chain7。
# chain7 の step は chain6 の判定で決める(chain6 ≥ chain5=27 なら 8000、未満なら 4000)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
while pgrep -f "chain_pi_t3_official.sh|eval_t3_policy.py|policy_server.py" > /dev/null; do sleep 60; done
echo "=== chain6 終了 $(date '+%m/%d %H:%M') ==="
S6=$(grep -oE "★ 成功 [0-9]+/100" work/eval_t3official6_official.log 2>/dev/null | grep -oE "[0-9]+/" | tr -d /)
if grep -qE "Could not load|without loading" work/t3_official6_server.log 2>/dev/null; then echo "★ chain6 の評価は重み無し(無効)。何も消さず停止"; exit 1; fi
[ -n "$S6" ] || { echo "★ chain6 の成功数が読めない。停止"; exit 1; }
echo "chain6 公式成功 $S6/100 (chain5=27)"
if [ "$S6" -ge 27 ]; then STEPS7=8000; LOSER=official5; else STEPS7=4000; LOSER=official6; fi
# 負けた方の checkpoint(10.5GB)を消して chain7 の保存領域を確保。partial.pt は残す(rebuild_ckpt.py で復元可)
rm -rf work/sft_t3_${LOSER}/checkpoint
echo "$(date '+%Y-%m-%d %H:%M') rm -rf work/sft_t3_${LOSER}/checkpoint (10.5GB, chain5=27 vs chain6=${S6} の負け側。trained_params.partial.pt 保持、rebuild_ckpt.py で再構築可。chain7 の保存領域確保)" >> ~/deletion_ledger.txt
echo "=== 採取 v1c/v1d 開始 $(date '+%m/%d %H:%M') (空き $(df -g / | tail -1 | awk '{print $4}')GB) ==="
G=work/pool_t3_official/grasp_poses_v2.json
rm -rf work/pool_t3_official_v1c work/pool_t3_official_v1d
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.04 --goal-jitter 0.5 --seed 33 --out work/pool_t3_official_v1c --grasp-json $G > work/rh_official_v1c.log 2>&1 &
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.06 --goal-jitter 0.5 --seed 44 --out work/pool_t3_official_v1d --grasp-json $G > work/rh_official_v1d.log 2>&1 &
wait
echo "=== 採取終了 $(date '+%m/%d %H:%M') ==="; grep -h '"task"' work/rh_official_v1c.log work/rh_official_v1d.log | cut -c1-160
rm -rf work/pool_official7; mkdir -p work/pool_official7/rev
for f in work/pool_official5/rev/*.npz; do ln "$f" "work/pool_official7/rev/$(basename $f)"; done
for d in v1c v1d; do for f in work/pool_t3_official_$d/*.npz; do [ -e "$f" ] && ln "$f" "work/pool_official7/rev/${d}__$(basename $f)"; done; done
echo "束ね: $(ls work/pool_official7/rev | wc -l) ファイル"
echo "=== chain7 開始 $(date '+%m/%d %H:%M') STEPS=$STEPS7 ==="
MINFILES=3 GATE_MAX=0.5 TAG=official7 DATA=work/pool_official7 STEPS=$STEPS7 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain7.log 2>&1
echo "=== chain7 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた" work/eval_t3official7_official.log
