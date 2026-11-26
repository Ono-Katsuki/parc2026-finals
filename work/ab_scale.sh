#!/bin/zsh
# 推論時の並進倍率 A/B(2026-09-08): chain9(29/100)のモデルで PARC_ACT_SCALE=1.3 / 1.6 を公式 100 本。
# 倍率 1.0 は eval_t3official9_official.json(29/100)が対照。終了後に chain10(SET=m20)を続けて着火する。
setopt nullglob
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
TAG=official9; PORT=8038
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_${TAG}/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_ab_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/t3_ab_server.log && { echo "★ サーバ起動失敗"; tail -12 work/t3_ab_server.log; break; }
  sleep 5
done
for S in 1.3 1.6; do
  T=${S/./}
  echo "=== scale $S 開始 $(date '+%m/%d %H:%M') ==="
  PARC_ACT_SCALE=$S PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
    --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
    --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
    --server-url http://127.0.0.1:$PORT --limit 0 --episodes 25 \
    --out work/eval_t3${TAG}_s${T}_official.json > work/eval_t3${TAG}_s${T}_official.log 2>&1
  grep -E "★ 成功|掴めた|使い切り" work/eval_t3${TAG}_s${T}_official.log
done
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
echo "=== A/B 終了 $(date '+%m/%d %H:%M') → chain10 着火 ==="
SET=m20 zsh work/queue_chain10.sh
