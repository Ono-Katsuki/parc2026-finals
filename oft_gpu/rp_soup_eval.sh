#!/bin/bash
# 2 レグ間の重み平均(soup)を Pod で焼いて対応評価する(2026-09-08)。
#   既定: A=f5rep/ckpt_27000(t2 66.9 / t1 89.4、RIS・Camera 得意) × B=risonly/ckpt_36000(Sensor・Objects 得意)
#   soup_from_adapters.py は α/2 ずつ順に焼く = (merged_A + merged_B)/2。
#   結果は state/results/eval_<LEGNAME>1_{t2,t1r}(bal_curve.py の eval_<leg><step>_<set> 形式、step=1 の行)。
#   アダプタは Pod から削除済みなので HF(runs/<leg>/ckpt_<n>/、"--" は "__" に置換済み)から引く。
#   使い方: nohup bash rp_soup_eval.sh > state/logs/soup_eval.log 2>&1 &
set -uo pipefail
ROOT=${ROOT:-/workspace/parc}; KIT=${KIT:-$ROOT/kit}; LP=${LP:-$ROOT/LIBERO-plus}
VENV=${VENV:-/workspace/venv_parc}; PY=$VENV/bin/python; PYBOOT=${PYBOOT:-/workspace/venv_boot/bin/python}
P=${P:-$ROOT/state}; RES=$P/results; VENDOR=$KIT/finals_sub/vendor
mkdir -p "$P/logs" "$RES" "$P/t1csv" "$ROOT/runs"
A_LEG=${A_LEG:-f5rep}; A_CK=${A_CK:-27000}; B_LEG=${B_LEG:-risonly}; B_CK=${B_CK:-36000}
LEGNAME=${LEGNAME:-soupa}; PORT=${PORT:-8180}; EVAL_EPS=4; EVAL_SEED0=200
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date '+%m/%d %H:%M') $*"; }

# ★ コンテナ層は stop/start で消える(runpod_train_f5.sh と同じ復旧)
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
"$PY" -c "import wand.image" 2>/dev/null || { apt-get install -y -qq libmagickwand-dev > /dev/null 2>&1; "$PY" -m pip install -q Wand; }
nvidia-smi --query-gpu=name --format=csv,noheader || { log "★ GPU 無し"; exit 1; }

# 1) アダプタを HF から引く(無ければ)
fetch_ck() {  # fetch_ck <leg> <step>
  local d=$ROOT/runs/${1}_s0/ckpt_$2
  [ -s "$d/adapter_model.safetensors" ] && { log "  $d あり"; return 0; }
  mkdir -p "$d"
  "$PYBOOT" - "$1" "$2" "$d" <<'EOF' || return 1
import os, sys
from huggingface_hub import HfApi, hf_hub_download
leg, ck, d = sys.argv[1], sys.argv[2], sys.argv[3]
rid = "katsukiono/parc2026-box"; api = HfApi()
pre = f"runs/{leg}/ckpt_{ck}/"
files = [f for f in api.list_repo_files(rid, repo_type="dataset") if f.startswith(pre)]
if not files: raise SystemExit(f"★ HF に {pre} が無い")
for f in files:
    p = hf_hub_download(rid, f, repo_type="dataset", local_dir="/workspace/dl")
    name = os.path.basename(f).replace("__", "--")   # ★ アップロード時に "--" を "__" に置換していた
    os.replace(p, os.path.join(d, name))
print("  fetched", len(files), "files →", d)
EOF
}
log "1) アダプタ取得"
fetch_ck "$A_LEG" "$A_CK" || exit 1
fetch_ck "$B_LEG" "$B_CK" || exit 1

# 2) soup を焼く
M=$ROOT/model_${LEGNAME}1
if [ ! -e "$M/config.json" ]; then
  log "2) soup 焼き込み $A_LEG/$A_CK × $B_LEG/$B_CK → $M (du $(du -sBG /workspace | cut -f1))"
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" \
    --a "$ROOT/runs/${A_LEG}_s0/ckpt_$A_CK" --b "$ROOT/runs/${B_LEG}_s0/ckpt_$B_CK" \
    --vendor "$VENDOR" --out "$M" > "$P/logs/bake_${LEGNAME}.log" 2>&1 || { log "★ 焼き込み失敗"; tail -8 "$P/logs/bake_${LEGNAME}.log"; rm -rf "$M"; exit 1; }
  "$PY" - "$M/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; cfg = json.load(open(p)); v = str(cfg.get("_name_or_path", ""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    cfg["_name_or_path"] = "openvla-oft"; json.dump(cfg, open(p, "w"), indent=2)
EOF
fi

# 3) 対応評価(runpod_train_f5.sh の t12_eval と同じ引数・seed)
t12() {  # t12 <t2|t1r>
  local set=$1 tf nt name out
  case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
  name=${LEGNAME}1_$set; out=$ROOT/eval_$name
  [ -f "$RES/eval_$name/DONE" ] && { log "  [$name] 済み"; return 0; }
  log "  [$name] 開始 port $PORT ($tf × $EVAL_EPS ep)"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
  env PARC_OFT_MODEL="$M" PYTHONPATH="$VENDOR:$KIT/oft" \
    setsid "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port "$PORT" > "$P/logs/srv12_$name.log" 2>&1 < /dev/null &
  local SRV=$! i
  for i in $(seq 1 180); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break
    grep -q Traceback "$P/logs/srv12_$name.log" 2>/dev/null && { log "★ サーバ起動失敗"; tail -12 "$P/logs/srv12_$name.log"; kill $SRV; return 1; }
    sleep 5
  done
  mkdir -p "$out"
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_EVAL=1 PARC_SEED0="$EVAL_SEED0" \
    PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$KIT/work/evalcfg/$tf" \
    PARC_OUT="$out" PARC_MODEL_PATH="$M" PARC_T1_TASKS_CSV="$P/t1csv/$name.csv" \
    "$PY" "$KIT/work/collect_dpo.py" "$EVAL_EPS" "$nt" > "$P/logs/eval_$name.log" 2>&1
  local rc=$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  local n; n=$(ls "$out"/*.npz 2>/dev/null | wc -l)
  if [ "$rc" -eq 0 ] && [ "$n" -gt 0 ]; then
    touch "$out/DONE"; rm -rf "$RES/eval_$name"; cp -r "$out" "$RES/"; log "  [$name] 完了 ($n タスク)"
  else
    log "  ★ [$name] 空振り(rc=$rc npz=$n)"; tail -8 "$P/logs/srv12_$name.log"; return 1
  fi
}
log "3) 対応評価"
t12 t2
t12 t1r
"$PY" "$KIT/oft_gpu/bal_curve.py" --res "$RES" --leg "$LEGNAME" --out "$RES/${LEGNAME}_curve.md" --ab "$RES/ab_curve.md" 2>&1 | tail -2
if [ -f "$RES/eval_${LEGNAME}1_t2/DONE" ] && [ -f "$RES/eval_${LEGNAME}1_t1r/DONE" ]; then
  rm -rf "$ROOT/eval_${LEGNAME}1_t2" "$ROOT/eval_${LEGNAME}1_t1r"
  # ★ 焼き込み(15GB)はアダプタ 2 つから 2 分で再現できる。T3 の評価が同じ枠を使うので消す
  [ "${KEEP_MODEL:-0}" = 1 ] || { rm -rf "$M"; echo "$(date +%Y-%m-%d\ %H:%M) rm $M (15GB、soup 焼き込み。$A_LEG/$A_CK × $B_LEG/$B_CK から再現可)" >> "$P/deletion_ledger_pod.txt"; }
  log "SOUP_EVAL_DONE $LEGNAME (du $(du -sBG /workspace | cut -f1))"
else
  log "★ SOUP_EVAL_INCOMPLETE $LEGNAME"
fi
