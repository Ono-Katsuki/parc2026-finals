#!/bin/zsh
# 人手デモ(libero_90 順方向、合成ゼロ)だけで π₀.₅(v044起点)を SFT → 公式T3 4タスク(25ep, init注入)
# + t3_holdout(50×2) を評価する。狙いは判定: 「これらのシーンを正しく置く動きを見せる」だけで
# 公式 T3 の alphabet_soup / red mug が 0/25 から動くか。動けば反転データを2層目に積む。
# ★ MPS 15GB級学習と sim は同居させない → replay / reverse_harvest の完走を待ってから始める。
set -uo pipefail
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
# ★ paligemma のトークナイザは finals_pi/model_weights/hf_cache にある(policy_server.py と同じ)。
#   trainer は HF_HUB_OFFLINE=1 を立てるが cache の場所は指定しないので、~/.cache に無いと落ちる(2026-09-03 実測)
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
TAG=${TAG:-human}
DATA=${DATA:-work/pool_human_replay}
STEPS=${STEPS:-2000}
echo "=== 評価のみ(TAG=$TAG) $(date "+%m/%d %H:%M") ==="
[ -d work/sft_t3_${TAG}/checkpoint ] || { echo "★ checkpoint 無し"; tail -5 work/t3_sft_${TAG}.log; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json \
         policy_preprocessor_step_2_normalizer_processor.safetensors \
         policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_${TAG}/checkpoint/$f" ] || cp "finals_pi/model_weights/policy/$f" "work/sft_t3_${TAG}/checkpoint/$f"
done
./venv/bin/python - "$TAG" <<'PY'
import hashlib, sys, pathlib
p = pathlib.Path(f"work/sft_t3_{sys.argv[1]}/checkpoint/model.safetensors")
print("checkpoint sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16], p.stat().st_size)
PY

echo "=== 評価(公式4タスク×25ep init注入 + holdout 50×2) $(date '+%m/%d %H:%M') ==="
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_${TAG}/checkpoint" policy
cd ~/dev/PARC2026_pre
PORT=8037
# ★ 評価(policy_server + sim)の前に採取 sim の完走を待つ(学習中は同居可、評価とは不可)
while pgrep -f "rh_official.py" > /dev/null; do sleep 120; done
echo "=== 採取 sim 無しを確認、評価開始 $(date "+%m/%d %H:%M") ==="
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_${TAG}_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/t3_${TAG}_server.log && { echo "★ サーバ起動失敗"; tail -12 work/t3_${TAG}_server.log; break; }
  sleep 5
done
PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 25 \
  --out work/eval_t3${TAG}_official.json > work/eval_t3${TAG}_official.log 2>&1
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:$PORT --limit 50 --episodes 2 \
  --out work/eval_t3${TAG}_holdout.json > work/eval_t3${TAG}_holdout.log 2>&1
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
echo "--- 公式"; tail -8 work/eval_t3${TAG}_official.log
echo "--- holdout"; grep "成功" work/eval_t3${TAG}_holdout.log | tail -2
echo "=== π 人手SFT+評価 完了 $(date '+%m/%d %H:%M') ==="
