#!/bin/bash
# 2026-09-12: Pod 版のレグ実行器(チェーンは zsh 専用構文 ${=EXTRA} があるので zsh で起動。CUDA は学習面 fp32 × 入力 bf16 が Linear で落ちるので --suffix-dtype fp32)(Mac の work/run_pi_legs.sh と同じ流れ、bal 待ちは無し)。
#   各レグ: subsample(offset)→ chain_pi_t3_legs_pod.sh(STEPS、cuda)→ 公式 4×25(毎レグ)/ ベンチ+holdout(偶数レグ)
#           → checkpoint と評価 json を HF runs/pi_legs/<tag>/ へ退避 → 前レグの checkpoint を削除(台帳は Pod 内)
#   使い方: cd /workspace/pi/PARC2026_pre && PREV_TAG=bal_leg1 K0=2 nohup bash oft_gpu/pi_pod/rp_pi_legs_pod.sh > work/chain_legs_pod.log 2>&1 &
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
say() { echo "$(date '+%m/%d %H:%M') $*"; }
LEGS=${LEGS:-12}; STEPS=${STEPS:-10000}; PER=${PER:-60}; K0=${K0:-2}; DEADLINE=${DEADLINE:-"2026-09-16 06:00"}
prev_tag=${PREV_TAG:?PREV_TAG(起点の tag)}
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
[ -f "work/sft_t3_$prev_tag/checkpoint/model.safetensors" ] || { say "★ 起点 work/sft_t3_$prev_tag/checkpoint が無い"; exit 1; }
say "起点 $prev_tag、レグ $K0 から $STEPS step ずつ、締切 $DEADLINE"

for k in $(seq $K0 $((K0 + LEGS - 1))); do
  if [ "$(date '+%Y-%m-%d %H:%M')" \> "$DEADLINE" ]; then say "DEADLINE を過ぎたので新レグを始めない"; break; fi
  tag=pod_leg$k; data=work/pool_mix_$tag
  full=0; [ $((k % 2)) -eq 0 ] && full=1
  say "=== レグ $k($tag): offset $((PER*k)) → 学習 $STEPS step(起点 $prev_tag)→ 評価(公式$( [ $full = 1 ] && echo '+ベンチ+holdout')) ==="
  rm -rf "$data"; mkdir -p "$data/rev" "$data/fwd"
  ./venv/bin/python work/subsample_pool.py --src work/pool_t3_synth --out "$data/rev" --per-task $PER --offset $((PER*k))
  ./venv/bin/python work/subsample_pool.py --src work/pool_human_replay --out "$data/fwd" --per-task 10 --offset $((10*k))
  POLICY_INIT="work/sft_t3_$prev_tag/checkpoint" EVAL_BENCH=$full EVAL_HOLDOUT=$full \
  MINFILES=8 GATE_MAX=0.5 TAG=$tag DATA=$data STEPS=$STEPS \
    TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device cuda --suffix-dtype fp32" \
    zsh work/chain_pi_t3_legs_pod.sh > work/chain_$tag.log 2>&1
  rc=$?
  off=$(grep -aE '★ 成功' work/eval_t3${tag}_official.log 2>/dev/null | tail -1)
  say "レグ $k 完了 rc=$rc 公式: ${off:-無し} / ベンチ: $(grep -aE '★ 成功' work/eval_t3${tag}_bench.log 2>/dev/null | tail -1) / sha: $(grep -a 'checkpoint sha256' work/chain_$tag.log | tail -1)"
  [ -d work/sft_t3_$tag/checkpoint ] || { say "★ レグ $k の checkpoint が無い。止める"; tail -5 work/chain_$tag.log; break; }
  rm -rf "$data"
  say "  HF へ退避 runs/pi_legs/$tag"
  ./venv/bin/python - "$tag" <<'EOF' || say "  ★ HF 退避失敗(続行)"
import sys, glob
from huggingface_hub import HfApi
tag = sys.argv[1]; api = HfApi(); rid = "katsukiono/parc2026-box"
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=f"work/sft_t3_{tag}/checkpoint", path_in_repo=f"runs/pi_legs/{tag}/checkpoint")
for f in glob.glob(f"work/eval_t3{tag}_*.json") + glob.glob(f"work/eval_t3{tag}_*.log") + [f"work/chain_{tag}.log", f"work/t3_sft_{tag}.log"]:
    try: api.upload_file(path_or_fileobj=f, path_in_repo=f"runs/pi_legs/{tag}/" + f.split("/")[-1], repo_id=rid, repo_type="dataset")
    except Exception as e: print("skip", f, e)
print("HF_UP_OK", tag)
EOF
  if [ -d work/sft_t3_$prev_tag/checkpoint ]; then
    rm -rf work/sft_t3_$prev_tag/checkpoint work/sft_t3_$prev_tag/trained_params.partial.pt
    echo "$(date '+%Y-%m-%d %H:%M') rm work/sft_t3_$prev_tag/checkpoint (Pod、前レグ。HF runs/pi_legs/$prev_tag に退避済み)" >> work/deletion_ledger_pod.txt
  fi
  prev_tag=$tag
done
say "PI_LEGS_POD_DONE 最終: $prev_tag"
