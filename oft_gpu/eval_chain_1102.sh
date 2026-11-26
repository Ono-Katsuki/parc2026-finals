#!/bin/bash
# ★ 11/02 「本当にOFTが強いか評価も忘れないように」(ユーザー): π と OFT を 2 つの条件(init 0 の 400 課題 / init 0〜3 の物差し)でそろえる評価の列。
#   GPU は OFT の学習(53GB)と T3 の π と並ぶので評価サーバは 1 本ずつ(順番に)。記録 records/2026-10-30/r3x.md「11/02 OFT へ」。
#   (0) 先の列(ruler_eval の T2 t2 → T1 t1r)が終わるのを待つ (1) π T2 r3t2m3 50k を memG(init 0・400 課題)
#   (2) OFT r2t1sel 18k(R2 の T2 提出物の元、HF HF_MODELS_USER adapters/r2t1sel_s0/ckpt_18000)を memE2(同じ 400 課題・init 0・seed 42)
#   usage: setsid nohup bash ~/r3x/eval_chain_1102.sh >> ~/data/parc/eval_chain_1102.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc
say() { echo "$(date -u '+%m/%d %H:%M:%S') eval_chain: $*"; }
say "待機: 先の列(T1 t1r)の終わり"
for _ in $(seq 1 360); do [ -f "$P/results/r3_r3t1msc14000_t1r/DONE" ] && break; pgrep -f "ruler_eval.sh /work/r3t1ms_c14000" > /dev/null || [ -f "$P/results/r3_r3t1msc14000_t1r/DONE" ] || { sleep 60; pgrep -f "ruler_eval.sh" > /dev/null || break; }; sleep 60; done
say "(1) π T2 r3t2m3 50k × memG"
bash ~/r3x/ruler_eval.sh /work/pi/runs/pi_r3t2m3/ckpt_50000 r3t2m3c50000 memG
say "(2) OFT r2t1sel 18k × memE2"
A=/work/adapters_dl/r2t1sel_s0_ckpt_18000
if [ ! -f "$A/adapter_model.safetensors" ]; then
  HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$HOME/venv_parc/bin/python" - "$A" <<'PY' || { say "★ r2t1sel のアダプタを取れない"; exit 1; }
import os, sys, shutil
from huggingface_hub import snapshot_download
dst = sys.argv[1]; tmp = dst + ".dl"
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t1sel_s0/ckpt_18000/*"], local_dir=tmp)
os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(f"{tmp}/adapters/r2t1sel_s0/ckpt_18000", dst); shutil.rmtree(tmp, ignore_errors=True)
print("ok", sorted(os.listdir(dst))[:8])
PY
  for _f in "$A"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$A/$(basename "$_f" | sed 's/__/--/')"; done
fi
for _ in $(seq 1 120); do [ -f /work/model_r1base/.complete ] && break; sleep 60; done
bash ~/r3x/oft_ruler_eval.sh "$A" r2t1sel18k memE2
say "EVAL_CHAIN_1102_DONE"
