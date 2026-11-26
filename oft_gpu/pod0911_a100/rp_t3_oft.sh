#!/bin/bash
# T3 を OFT(f5rep ckpt_27000 を焼いた重み)から学習する(2026-09-08)。
#   仮説: T1/T2 で強い OFT の土台(場面理解・把持・決断的な動き)は T3 の新手順にも効く。
#   データ: Mac の select_t3oft.py が選んだ速いデモ(pools/data_t3oft、dpo スキーマ + task_meta.json + SELECT.json)。
#   学習: train_oft_sft.py --model model_f5rep27000(焼き込み済み)に LoRA r=32 を新規。batch 4 × accum 16、lr 1e-4。
#   評価: ckpt ごとに base=model_f5rep27000 で焼き(soup a=b)→ finals_sub/policy_server.py(採点と同じ msgpack)→
#         eval_t3_policy.py 公式 4 タスク × 25 本(+holdout 50×2)。結果 state/results/t3_oft<step>_official.json
#   使い方: nohup bash rp_t3_oft.sh > state/logs/t3_oft.log 2>&1 &
#   ノブ: STEPS(既定 27000) SAVE_EVERY(9000) EVAL_STEPS("9000 18000 27000") BASE_LEG/BASE_CK(f5rep/27000) STRIDE(5)
set -uo pipefail
ROOT=${ROOT:-/workspace/parc}; KIT=${KIT:-$ROOT/kit}; LP=${LP:-$ROOT/LIBERO-plus}; FIN=${FIN:-$ROOT/finrepo}
VENV=${VENV:-/workspace/venv_parc}; PY=$VENV/bin/python; PYBOOT=${PYBOOT:-/workspace/venv_boot/bin/python}
P=${P:-$ROOT/state}; RES=$P/results; VENDOR=$KIT/finals_sub/vendor
LEG=${LEG:-t3oft}; BASE_LEG=${BASE_LEG:-f5rep}; BASE_CK=${BASE_CK:-27000}
DATA=${DATA:-$ROOT/pools/data_t3oft}; STEPS=${STEPS:-27000}; SAVE_EVERY=${SAVE_EVERY:-9000}
EVAL_STEPS=${EVAL_STEPS:-"9000 18000 27000"}; STRIDE=${STRIDE:-5}
BATCH=4; ACCUM=16; LR=1e-4; SEED=0
RUN=$ROOT/runs/${LEG}_s$SEED
# BASE_OVERRIDE: 既に焼いてある重みを土台にする(継続学習。LR は一定なので暖機再開でよい)
BASE=${BASE_OVERRIDE:-$ROOT/model_${BASE_LEG}${BASE_CK}}
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date '+%m/%d %H:%M') $*"; }
du_g() { du -sBG /workspace 2>/dev/null | cut -f1; }
mkdir -p "$P/logs" "$RES" "$RUN"

[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
"$PY" -c "import wand.image" 2>/dev/null || { apt-get install -y -qq libmagickwand-dev > /dev/null 2>&1; "$PY" -m pip install -q Wand; }
nvidia-smi --query-gpu=name --format=csv,noheader || { log "★ GPU 無し"; exit 1; }
[ -f "$DATA/task_meta.json" ] && [ "$(ls "$DATA"/*.npz 2>/dev/null | wc -l)" -ge 4 ] || { log "★ データが無い: $DATA"; exit 1; }
for f in oft/train_oft_sft.py oft/convert_data.py work/dpo_data_loader.py oft_gpu/soup_from_adapters_gpu.py finals_sub/policy_server.py work/eval_t3_policy.py; do
  [ -e "$KIT/$f" ] || { log "★ kit に $f が無い"; exit 1; }
done
[ -d "$FIN/compe/t3/assets/bddl_files/libero_t3" ] || { log "★ finrepo の T3 bddl が無い: $FIN"; exit 1; }

# 0) ベースのアダプタを HF から(無ければ)
fetch_ck() {
  local d=$ROOT/runs/${1}_s0/ckpt_$2
  [ -s "$d/adapter_model.safetensors" ] && return 0
  mkdir -p "$d"
  "$PYBOOT" - "$1" "$2" "$d" <<'EOF' || return 1
import os, sys
from huggingface_hub import HfApi, hf_hub_download
leg, ck, d = sys.argv[1], sys.argv[2], sys.argv[3]
rid = "katsukiono/parc2026-box"; api = HfApi(); pre = f"runs/{leg}/ckpt_{ck}/"
files = [f for f in api.list_repo_files(rid, repo_type="dataset") if f.startswith(pre)]
if not files: raise SystemExit(f"★ HF に {pre} が無い")
for f in files:
    p = hf_hub_download(rid, f, repo_type="dataset", local_dir="/workspace/dl")
    os.replace(p, os.path.join(d, os.path.basename(f).replace("__", "--")))
print("  fetched", len(files), "→", d)
EOF
}
fix_name() { "$PY" - "$1/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; cfg = json.load(open(p)); v = str(cfg.get("_name_or_path", ""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    cfg["_name_or_path"] = "openvla-oft"; json.dump(cfg, open(p, "w"), indent=2)
EOF
}
if [ -n "${BASE_OVERRIDE:-}" ]; then
  log "0) 土台は指定済み: $BASE (du $(du_g))"
  [ -e "$BASE/config.json" ] || { log "★ BASE_OVERRIDE が無い: $BASE"; exit 1; }
else
  log "0) ベース $BASE_LEG/ckpt_$BASE_CK (du $(du_g))"
  fetch_ck "$BASE_LEG" "$BASE_CK" || exit 1
fi

# 1) ベースを焼く(f5rep 27k 単体 = soup a=b)。以後の LoRA はこの重みの上に載る
if [ -z "${BASE_OVERRIDE:-}" ] && [ ! -e "$BASE/config.json" ]; then
  log "1) ベース焼き込み → $BASE"
  "$PY" "$KIT/oft_gpu/soup_from_adapters_gpu.py" --base "$ROOT/oft_model" \
    --a "$ROOT/runs/${BASE_LEG}_s0/ckpt_$BASE_CK" --b "$ROOT/runs/${BASE_LEG}_s0/ckpt_$BASE_CK" \
    --vendor "$VENDOR" --out "$BASE" > "$P/logs/bake_${BASE_LEG}${BASE_CK}.log" 2>&1 || { log "★ ベース焼き込み失敗"; tail -8 "$P/logs/bake_${BASE_LEG}${BASE_CK}.log"; rm -rf "$BASE"; exit 1; }
  fix_name "$BASE"
fi
ls "$BASE"/*_checkpoint.pt >/dev/null 2>&1 || { log "★ $BASE に action_head/proprio の checkpoint が無い"; exit 1; }

# 2) 学習(既に終点 ckpt があれば飛ばす)
FINAL=$RUN/ckpt_$STEPS
if [ ! -s "$FINAL/adapter_model.safetensors" ]; then
  log "2) 学習 $LEG: steps=$STEPS batch=$BATCH accum=$ACCUM lr=$LR stride=$STRIDE data=$DATA (du $(du_g))"
  PARC_CHUNK_STRIDE=$STRIDE PARC_OFT_MODEL="$BASE" PYTHONPATH="$KIT/oft" "$PY" "$KIT/oft/train_oft_sft.py" \
    --model "$BASE" --vendor "$VENDOR" --data "$DATA" --loader "$KIT/work" --meta "$DATA/task_meta.json" \
    --out "$RUN" --steps "$STEPS" --save-every "$SAVE_EVERY" --batch $BATCH --accum $ACCUM --lr $LR --seed $SEED \
    > "$P/logs/train_$LEG.log" 2>&1
  rc=$?
  grep -E "配合|学習サンプル|フレーム|★" "$P/logs/train_$LEG.log" | head -12
  [ "$rc" -eq 0 ] && [ -s "$FINAL/adapter_model.safetensors" ] || { log "★ 学習失敗 rc=$rc"; tail -12 "$P/logs/train_$LEG.log"; exit 1; }
  log "  学習完了 ckpt: $(ls "$RUN")"
fi

# 3) ckpt ごとに焼いて T3 公式 + holdout を評価
eval_ckpt() {  # eval_ckpt <step>
  local s=$1 name=${LEG}$1 M SRV SP i
  M=$ROOT/model_$name; SRV=$ROOT/srv_$name
  [ -s "$RES/t3_${name}_official.json" ] && { log "  [$name] 済み"; return 0; }
  [ -s "$RUN/ckpt_$s/adapter_model.safetensors" ] || { log "  ★ ckpt_$s が無い"; return 1; }
  if [ ! -e "$M/config.json" ]; then
    log "  [$name] 焼き込み (du $(du_g))"
    "$PY" "$KIT/oft_gpu/soup_from_adapters_gpu.py" --base "$BASE" --a "$RUN/ckpt_$s" --b "$RUN/ckpt_$s" \
      --vendor "$VENDOR" --out "$M" > "$P/logs/bake_$name.log" 2>&1 || { log "  ★ 焼き込み失敗"; tail -5 "$P/logs/bake_$name.log"; rm -rf "$M"; return 1; }
    fix_name "$M"
  fi
  # 採点ハーネスと同じサーバ(finals_sub/policy_server.py、msgpack /reset /act)を eval_ckpt.sh と同じ配置で
  rm -rf "$SRV"; mkdir -p "$SRV/model_weights/policy"
  cp "$KIT/finals_sub/policy_server.py" "$SRV/"; ln -s "$VENDOR" "$SRV/vendor"
  for f in "$M"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$SRV/model_weights/";; *) ln -s "$f" "$SRV/model_weights/policy/";; esac; done
  ln -s "$KIT/finals_sub/model_weights/hf_cache" "$SRV/model_weights/hf_cache" 2>/dev/null || ln -s "$ROOT/oft_model" "$SRV/model_weights/hf_cache" 2>/dev/null || true
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
  setsid "$PY" "$SRV/policy_server.py" --port 8320 > "$P/logs/srv_$name.log" 2>&1 < /dev/null &
  SP=$!
  for i in $(seq 1 120); do
    curl -s -o /dev/null http://127.0.0.1:8320/health && break
    grep -q Traceback "$P/logs/srv_$name.log" 2>/dev/null && { log "  ★ サーバ起動失敗"; tail -10 "$P/logs/srv_$name.log"; kill $SP; return 1; }
    sleep 5
  done
  log "  [$name] 公式 4×25"
  PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" \
    --bddl-dir "$FIN/compe/t3/assets/bddl_files/libero_t3" --init-dir "$FIN/compe/t3/assets/init_files/libero_t3" \
    --server-url http://127.0.0.1:8320 --limit 0 --episodes 25 \
    --out "$RES/t3_${name}_official.json" > "$P/logs/eval_t3_${name}_official.log" 2>&1
  grep -E "★ 成功|掴めた|使い切り|累計" "$P/logs/eval_t3_${name}_official.log" | tail -6
  if [ -d "$KIT/work/t3_holdout" ]; then
    log "  [$name] holdout 50×2"
    PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout" \
      --server-url http://127.0.0.1:8320 --limit 50 --episodes 2 \
      --out "$RES/t3_${name}_holdout.json" > "$P/logs/eval_t3_${name}_holdout.log" 2>&1
    grep -E "★ 成功|使い切り" "$P/logs/eval_t3_${name}_holdout.log" | tail -2
  fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  rm -rf "$SRV" "$M"; log "  [$name] 焼き込み削除 (du $(du_g))"
}
log "3) 評価 steps: $EVAL_STEPS"
for s in $EVAL_STEPS; do eval_ckpt "$s"; done
log "T3_OFT_DONE $LEG (アダプタ: $RUN、結果: $RES/t3_${LEG}*_official.json、du $(du_g))"
