#!/bin/bash
# 10/09 Runpod 学習レーン(ユーザーの指示)。
#   box の r2t3f(R1 から 18k、lr 1e-4、T3 手本 75% + 同じ場面の順方向 25%)を、katsukiono adapters/r2t3f_s0(直下 = step 18000、optimizer 込み)から
#   同じ配合のまま --resume で続ける。配合は kit の r2_legs.sh の r2t3f をそのまま使う(stride は R2T3F_PLAN=100k で固定 → box と同じ n_main / 配合)。
#   途中 ckpt は 9k ごとに ckpt_push.sh で katsukiono adapters/r2t3f_s0/ckpt_N へ(Mac の work/eval_r2t3f_mac.sh が拾って train-cond → cond3)。
#   評価レーン(rp_eval_1009.sh)は同じ Pod で並走し、model_r1base(ここで焼く)の .complete を待つ。
#   トークンは /workspace/tok/{main,data2}(Mac から、値は表示しない)。使い方:
#     setsid nohup bash /workspace/w/kit/oft_gpu/pod1009/rp_t3f_1009.sh > /workspace/w/run_train.log 2>&1 < /dev/null &
set -uo pipefail
W=/workspace/w; KIT=$W/kit; VB=/workspace/vb; VENV=$W/venv; PY=$VENV/bin/python; TOK=/workspace/tok; P=$W/parc
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0   # ★ 10/09 イメージが 1 にしているが学習 venv(hub 0.23)に hf_transfer が無く全取得が失敗する
VENDOR=$KIT/finals_sub/vendor
STEPS=${T3F_STEPS:-90000}; SAVE=${T3F_SAVE:-9000}
log() { echo "$(date '+%m/%d %H:%M') $*"; }
T0=$(date +%s); cost() { echo "経過 $(( ($(date +%s) - T0) / 60 )) 分"; }
mkdir -p "$W/logs" "$W/runs" /workspace/dl "$P"
for t in main data2; do [ -s "$TOK/$t" ] || { log "★ $TOK/$t が無い"; exit 1; }; done
cp "$TOK/data2" "$P/.hf_token_data2"; cp "$TOK/main" "$P/.hf_token_models"
dl() { HF_TOKEN=$(cat "$TOK/$1") "$VB/bin/python" - "${@:2}"; }

log "0) apt / 起動用 venv"
command -v zstd >/dev/null || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq zstd >/dev/null 2>&1; }
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q huggingface_hub; }

log "1) kit(katsukiono code/kit.tar.zst、sha 473759bd を期待)"
if [ ! -f "$KIT/oft/train_oft_sft.py" ]; then
  f=$(dl main <<'PY'
import os
from huggingface_hub import hf_hub_download
print(hf_hub_download("katsukiono/parc2026-box", "code/kit.tar.zst", repo_type="dataset", local_dir="/workspace/dl", token=os.environ["HF_TOKEN"]))
PY
) || exit 1
  log "  kit sha $(sha256sum "$f" | cut -c1-12)"
  mkdir -p "$KIT" && tar --zstd --no-same-owner -xf "$f" -C "$KIT" && rm -f "$f"
fi
dl main <<'PY' || exit 1
import os
from huggingface_hub import hf_hub_download
for p in ("code/pod1009/rp_t3f_1009.sh", "code/pod1009/rp_eval_1009.sh", "code/pod1009/merge_alpha.py"):
    hf_hub_download("katsukiono/parc2026-box", p, repo_type="dataset", local_dir="/workspace/dl", token=os.environ["HF_TOKEN"])
PY
mkdir -p "$KIT/oft_gpu/pod1009"; cp /workspace/dl/code/pod1009/*.sh "$KIT/oft_gpu/pod1009/"; cp /workspace/dl/code/pod1009/merge_alpha.py "$KIT/oft_gpu/"
grep -q r2t3f "$KIT/oft_gpu/r2_legs.sh" || { log "★ kit の r2_legs.sh に r2t3f が無い"; exit 1; }

log "2) venv(torch cu130 + 学習の依存)— $(cost)"
if [ ! -f "$VENV/ok" ]; then
  rm -rf "$VENV"
  command -v uv >/dev/null || pip install -q uv >/dev/null 2>&1
  uv venv --python 3.10 --seed "$VENV" || exit 1
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130 || exit 1
  grep -viE "^(torch|transformers)" "$KIT/oft/requirements.no-torch-pin.txt" > /tmp/req_oft.txt || true
  "$VENV/bin/pip" install -q -r /tmp/req_oft.txt || exit 1
  "$VENV/bin/pip" install -q peft==0.11.1 safetensors "timm==0.9.16" einops numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 || exit 1
  "$VENV/bin/pip" install -q tokenizers==0.19.1 huggingface_hub==0.23.0 "timm==0.9.16" || exit 1
  "$PY" -c "import tokenizers; assert tokenizers.__version__.startswith('0.19'), tokenizers.__version__" || { log "★ tokenizers のピンが戻らない"; exit 1; }
  [ "$(grep -c 'Moo Jin' "$VENDOR/transformers/models/llama/modeling_llama.py")" -ge 1 ] || { log "★ vendor が fork でない"; exit 1; }
  PYTHONPATH="$VENDOR" "$PY" -c "import torch, transformers, peft; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1
  touch "$VENV/ok"
fi

log "3) 公開ベース・R1 のアダプタ・r2t3f の 18k(optimizer 込み)— $(cost)"
[ -f "$W/oft_model/config.json" ] || dl main <<'PY' || exit 1
from huggingface_hub import snapshot_download
snapshot_download("Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata", local_dir="/workspace/w/oft_model", max_workers=16)
PY
[ -d "$W/r1_adapter/runs/f5rep/ckpt_27000" ] || dl main <<'PY' || exit 1
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["runs/f5rep/ckpt_27000/*"], local_dir="/workspace/w/r1_adapter")
PY
for _f in "$W"/r1_adapter/runs/f5rep/ckpt_27000/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
if [ ! -s "$W/res_r2t3f/optimizer.pt" ]; then
  dl main <<'PY' || exit 1
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t3f_s0/*"],
                  ignore_patterns=["adapters/r2t3f_s0/ckpt_*"], local_dir="/workspace/w/res_dl")
PY
  rm -rf "$W/res_r2t3f"; mv "$W/res_dl/adapters/r2t3f_s0" "$W/res_r2t3f"; rm -rf "$W/res_dl"
  for _f in "$W"/res_r2t3f/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
fi
grep -q '"step": 18000' "$W/res_r2t3f/trainer_state.json" || { log "★ r2t3f の再開点が 18000 でない"; exit 1; }

log "4) R1 の重みを焼く(評価レーンも使う)— $(cost)"
if [ ! -f "$W/model_r1base/.complete" ]; then
  rm -rf "$W/model_r1base"
  PYTHONPATH="$VENDOR" "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/oft_model" --a "$W/r1_adapter/runs/f5rep/ckpt_27000" \
    --b "$W/r1_adapter/runs/f5rep/ckpt_27000" --vendor "$VENDOR" --out "$W/model_r1base" > "$W/logs/r1base.log" 2>&1 || { log "★ R1 の焼き失敗"; tail -5 "$W/logs/r1base.log"; exit 1; }
  touch "$W/model_r1base/.complete"
fi

log "5) 配合 r2t3f(順方向の 865 本を HF_DATA2_USER から、T3 の手本は r2_legs が HF_DATA2_USER から)— $(cost)"
R2_DATA=$W/pools
if [ "$(ls "$R2_DATA/pool_l90_replay" 2>/dev/null | wc -l)" -lt 865 ]; then
  HF_TOKEN=$(cat "$TOK/data2") "$PY" - "$KIT/work/evalcfg/r2t3f_fwd_files.txt" "$R2_DATA" <<'PY' || { log "★ 順方向の取得失敗"; exit 1; }
import os, sys
from huggingface_hub import snapshot_download
fs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
snapshot_download("HF_DATA2_USER/parc2026-data2", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["pool_l90_replay/" + f for f in fs], local_dir=sys.argv[2], max_workers=16)
n = len([f for f in os.listdir(sys.argv[2] + "/pool_l90_replay") if f.endswith(".npz")])
print(f"  pool_l90_replay {n} / {len(fs)}", flush=True); raise SystemExit(0 if n >= len(fs) else 1)
PY
fi
if [ ! -s "$W/data_r2t3f/GROUPS.json" ]; then
  P="$P" ROOT="$W" KIT="$KIT" PYBOOT="$PY" R2_DATA="$R2_DATA" R2T3F_PLAN=100000 bash -c 'source "$KIT/oft_gpu/r2_legs.sh" >/dev/null 2>&1; r2_mix r2t3f' || { log "★ 配合に失敗"; exit 1; }
fi
log "  GROUPS $(cat "$W/data_r2t3f/GROUPS.json")(box は {\"t3dom\": 1, \"t3base\": 2, \"t3lang\": 11, \"fwd\": 5})"

log "6) 学習 r2t3f 18k → ${STEPS}(${SAVE} ごとに katsukiono へ)— $(cost)"
export HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=$(cat "$TOK/main")
PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=1 PYTHONPATH="$KIT/oft" \
  PARC_CKPT_HOOK="$KIT/oft_gpu/ckpt_push.sh" PARC_P="$P" PYBOOT="$PY" \
  "$PY" "$KIT/oft/train_oft_sft.py" --save-opt --model "$W/model_r1base" --vendor "$VENDOR" --data "$W/data_r2t3f" --loader "$KIT/work" \
    --meta "$W/task_meta_r2t3f.json" --out "$W/runs/r2t3f_s0" --steps "$STEPS" --save-every "$SAVE" \
    --batch 4 --accum 16 --lr 1e-4 --seed 0 --resume "$W/res_r2t3f" > "$W/logs/train_r2t3f.log" 2>&1
rc=$?; log "学習の終わり rc=$rc — $(cost)"
grep -E "resume|n_main|★" "$W/logs/train_r2t3f.log" | head -5
CK=$W/runs/r2t3f_s0/ckpt_$STEPS
if [ -d "$CK" ]; then
  dl main "$CK" "$STEPS" <<'PY'
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); dst = f"adapters/r2t3f_s0/ckpt_{sys.argv[2]}"
api.upload_folder(folder_path=sys.argv[1], path_in_repo=dst, repo_id="katsukiono/parc2026-box", repo_type="dataset", commit_message=f"pod 10/09 {dst}")
print("  上げた", dst, flush=True)
PY
fi
log "T3F_DONE — $(cost)"
