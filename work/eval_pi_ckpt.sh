#!/bin/zsh
# π checkpoint を Mac で評価する(2026-09-12)。usage: eval_pi_ckpt.sh <tag> [bench 0/1]
#   work/sft_t3_<tag>/checkpoint を finals_pi の policy symlink に張り、提出サーバ(finals_pi/policy_server.py)経由で
#   公式 4×25(init 注入)と、bench=1 なら生成ベンチ 34×2 を評価。結果は work/eval_t3<tag>_{official,bench}.{json,log}
#   chain_pi_t3_legs.sh の評価段と同じ手順(学習と policy_server は同居不可なので学習中は呼ばない)。
set -uo pipefail
cd ~/dev/PARC2026_pre
tag=${1:?tag}; bench=${2:-1}; PORT=8037
say() { echo "$(date '+%m/%d %H:%M') $*"; }
[ -f work/sft_t3_$tag/checkpoint/model.safetensors ] || { say "★ checkpoint 無し $tag"; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_2_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_$tag/checkpoint/$f" ] || cp "finals_pi/model_weights/policy_v044_orig/$f" "work/sft_t3_$tag/checkpoint/$f"
done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
while pgrep -f "train_sft_pi05|eval_t3_policy[.]py|finals_pi/policy_server[.]py|rh_official.py|harvest_search.py" > /dev/null; do sleep 60; done
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_${tag}/checkpoint" policy
cd ~/dev/PARC2026_pre
say "[$tag] サーバ起動 :$PORT"
./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_${tag}_server.log 2>&1 &   # ★ 採点と同じく環境変数なしで起動(既定値を検証する)
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/t3_${tag}_server.log && { say "★ サーバ起動失敗"; tail -12 work/t3_${tag}_server.log; break; }
  sleep 5
done
if [ -f work/eval_t3${tag}_official.json ]; then say "[$tag] 公式は評価済み(飛ばす)"; else
say "[$tag] 公式 4×25"
PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 25 \
  --out work/eval_t3${tag}_official.json > work/eval_t3${tag}_official.log 2>&1
grep -E "★ 成功|掴めた|使い切り" work/eval_t3${tag}_official.log | tail -3
fi
if [ "$bench" = 1 ]; then
  say "[$tag] ベンチ 34×2"
  ./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_bench \
    --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 \
    --out work/eval_t3${tag}_bench.json > work/eval_t3${tag}_bench.log 2>&1
  grep -E "★ 成功|掴めた" work/eval_t3${tag}_bench.log | tail -2
fi
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
say "EVAL_PI_DONE $tag 公式 $(grep -aE '★ 成功' work/eval_t3${tag}_official.log | tail -1) / ベンチ $(grep -aE '★ 成功' work/eval_t3${tag}_bench.log 2>/dev/null | tail -1)"
