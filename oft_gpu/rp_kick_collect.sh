#!/bin/bash
# 復帰行動の合成収集(仮説: RIS が他カテゴリを上げるのは復帰を教えるから → 開始姿勢の乱し + 途中の押しで復帰デモを作る)。
#   bash rp_kick_collect.sh setup            venv_pi(torch+transformers 5.5.4) と π₀.₅ ベースを入れ直す(quota 整理で消した)
#   bash rp_kick_collect.sh smoke            π サーバ 1 台 + 1 タスク 2 本で動作確認(PREROLL/KICK 有効)
#   bash rp_kick_collect.sh run <nsrv> <tasks.txt> <outdir> <tag> [eps]   本収集(nsrv サーバ、1 サーバ 1 クライアント)
set -uo pipefail
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=$ROOT/state
VPI=/workspace/venv_pi; PYPI=$VPI/bin/python; PY=/workspace/venv_parc/bin/python
PI_REPO=lerobot/pi05_libero_finetuned_v044; PI_PORT=8300
export HF_TOKEN=${HF_TOKEN:-$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")}
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
PREROLL=${PARC_PREROLL:-0}; RIS=${PARC_RIS:-0.15}; KICK=${PARC_KICK:-2,6,0.5}   # 09/07 以降は RIS 方式(関節角)。camera は preroll 8 で採った
say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"; }
envsim() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"; }
wait_http() { local i; for i in $(seq 1 120); do curl -s -o /dev/null "$1" && return 0; grep -q Traceback "$2" 2>/dev/null && { tail -5 "$2"; return 1; }; sleep 5; done; return 1; }
start_pi() {
  local i=${1:-0} port=$((PI_PORT + ${1:-0})) srv=$ROOT/srv_pi_${1:-0}
  curl -s -o /dev/null "http://127.0.0.1:$port/health" && { echo "  π サーバ #$i は起動済み"; return 0; }
  rm -rf "$srv"; mkdir -p "$srv/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$srv/"; ln -s "$KIT/finals_pi/vendor" "$srv/vendor"
  ln -s "$ROOT/pi_base/policy" "$srv/model_weights/policy"; ln -s "$KIT/finals_pi/model_weights/hf_cache" "$srv/model_weights/hf_cache"
  [ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
  PARC_IMGFIX=1 HF_HOME="$KIT/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$KIT/finals_pi/model_weights/hf_cache" \
    setsid "$PYPI" "$srv/policy_server.py" --port "$port" --host 127.0.0.1 > "$P/logs/srv_pi_$i.log" 2>&1 < /dev/null &
  echo $! > "$P/srv_pi_$i.pid"
  wait_http "http://127.0.0.1:$port/health" "$P/logs/srv_pi_$i.log" || return 1
  grep -q "without loading pretrained weights\|Could not load state dict" "$P/logs/srv_pi_$i.log" && { echo "★ π サーバ #$i が重みを読めていない"; return 1; }
  return 0
}
collect() {  # collect <port> <taskfile> <outdir> <tag> <eps> <ntask>
  envsim
  env PARC_POLICY_URL="http://127.0.0.1:$1" PARC_POLICY_PROTO=official PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$2" PARC_TASKS_LENIENT=1 \
      PARC_OUT="$3" PARC_MODEL_PATH="$ROOT/pi_base/policy" PARC_MODEL_ID="$PI_REPO" PARC_SEED0=${PARC_SEED0:-300} PARC_SUFFIX="_$4" \
      PARC_PREROLL=$PREROLL PARC_RIS=$RIS PARC_KICK=$KICK PARC_DIVERSE=${PARC_DIVERSE:-0} PARC_T1_TASKS_CSV="$P/t1csv/kick_$4.csv" \
      "$PY" "$KIT/work/collect_dpo.py" "$5" "$6"
}
mkdir -p "$P/logs" "$P/t1csv"
case ${1:-} in
setup)
  say "setup venv_pi"
  "$PYPI" -c "import torch, transformers" 2>/dev/null || {
    "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
    grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > "$P/req_pi.txt"; "$VPI/bin/pip" install -q --timeout 60 --retries 5 -r "$P/req_pi.txt" || exit 1; }
  "$PYPI" -c "import torch, transformers; print('  torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())" || exit 1
  say "setup π₀.₅ ベース ($PI_REPO)"
  [ -s "$ROOT/pi_base/policy/model.safetensors" ] || "$PYPI" -c "from huggingface_hub import snapshot_download; snapshot_download('$PI_REPO', local_dir='$ROOT/pi_base/policy')" || exit 1
  du -sh "$ROOT/pi_base"; echo "SETUP_DONE" ;;
smoke)
  say "smoke: π サーバ #0 + 1 タスク × 2 本 (PREROLL=$PREROLL KICK=$KICK)"
  start_pi 0 || exit 1
  head -1 "$P/rank_pi_objects.txt" > "$P/kick_smoke_tasks.txt"; cat "$P/kick_smoke_tasks.txt"
  collect $PI_PORT "$P/kick_smoke_tasks.txt" "$ROOT/pools/pool_kick_smoke" smoke 2 1 2>&1 | tail -6
  "$PY" - "$ROOT/pools/pool_kick_smoke" <<'PY'
import glob, json, sys, numpy as np
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m["episodes"]: print("  ", f.split("/")[-1][:50], {k: e[k] for k in ("seed", "success", "collided", "steps", "preroll", "kick", "kick_steps")})
PY
  echo "SMOKE_DONE" ;;
run)
  NSRV=$2; TF=$3; OUT=$4; TAG=$5; EPS=${6:-4}
  say "run: サーバ $NSRV 台、tasks=$TF → $OUT (PREROLL=$PREROLL KICK=$KICK eps=$EPS)"
  for i in $(seq 0 $((NSRV - 1))); do start_pi $i || exit 1; done
  NT=$(grep -c . "$TF"); for i in $(seq 0 $((NSRV - 1))); do awk -v n=$NSRV -v i=$i 'NR % n == i' "$TF" > "$P/kick_shard_${TAG}_$i.txt"; done
  PIDS=()
  for i in $(seq 0 $((NSRV - 1))); do
    collect $((PI_PORT + i)) "$P/kick_shard_${TAG}_$i.txt" "$OUT" "${TAG}_$i" "$EPS" "$NT" > "$P/logs/kick_${TAG}_$i.log" 2>&1 &
    PIDS+=($!)
  done
  # ★ bare wait はサーバ(setsid の子)も待ってしまい永久に返らない(09/07 camera で 1 時間空転)。収集器の PID だけ待つ
  # ★ 番犬: サーバが死んだら(焼き込みの OOM 等で 09/07 に 2 回)立て直す。収集器側は _act_retry で 10 分待つ
  while :; do
    alive=0; for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done; [ "$alive" = 1 ] || break
    for i in $(seq 0 $((NSRV - 1))); do
      curl -s -o /dev/null --max-time 10 "http://127.0.0.1:$((PI_PORT + i))/health" || { echo "  [番犬] π サーバ #$i 応答なし → 再起動 $(date '+%H:%M')"; f=$P/srv_pi_$i.pid; [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; start_pi $i; }
    done
    sleep 60
  done
  wait "${PIDS[@]}"; echo "RUN_DONE $TAG"; ls "$OUT"/*.npz 2>/dev/null | wc -l ;;
*) echo "usage: setup|smoke|run"; exit 1;;
esac
