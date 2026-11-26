#!/bin/bash
# ★ 11/02 リーダーボードの 8 本を box で公式のパイプライン(/work/finrepo の python -m pipeline)に通して、本ごとの成否・衝突・step・指標を見る。
#   記録 records/2026-10-30/r3x.md「11/02 T1 LB 0.525」。LB は配布の T1_TASKS.csv の 4 課題 × 2 本(T2 は T2_TASKS.csv の 8 課題 × 1 本と推定)。
#   π のサーバは評価レーンと同じく finals_pi + env なし + PARC_GOLDEN=0(提出の G 版の既定と同じ)。重みは <policy dir>。
#   usage: bash ~/r3x/lb_repro.sh <policy dir> <名前> [track1|track2] [1 課題の本数 既定 2] >> ~/data/parc/lb_repro.log 2>&1
set -uo pipefail
POL=$1; NAME=$2; TR=${3:-track1}; NE=${4:-2}; PORT=${LBR_PORT:-8661}
K=/work/kit; FIN=/work/finrepo; P=$HOME/data/parc; S=/work/lbr_srv_$NAME; OUT=/work/lb_repro/$NAME
say() { echo "$(date -u '+%m/%d %H:%M:%S') lb_repro[$NAME]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
[ -f "$POL/model.safetensors" ] || { say "★ $POL が無い"; exit 1; }
[ -f "$FIN/pipeline/__main__.py" ] || [ -d "$FIN/pipeline" ] || { say "★ $FIN/pipeline が無い"; exit 1; }
for _ in $(seq 1 60); do [ "$(gpu_free)" -ge "${LBR_NEED:-20000}" ] && break; sleep 30; done
rm -rf "$S" "$OUT"; mkdir -p "$S/model_weights" "$OUT"
cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$POL" "$S/model_weights/policy"
ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$OUT/srv.log" 2>&1 ) &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; grep -q Traceback "$OUT/srv.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
say "サーバ起動(GPU の空き $(gpu_free) MiB)→ 公式パイプライン $TR × $NE 本/課題"
( cd "$FIN" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="/work/LIBERO-plus:$FIN" PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 && \
  "$HOME/venv_parc/bin/python" -m pipeline --server-url "http://127.0.0.1:$PORT" --track "$TR" --n-episodes "$NE" --output-dir "$OUT" --verbose ) > "$OUT/pipeline.log" 2>&1
rc=$?
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "パイプライン rc=$rc"; grep -a -E "総合スコア|score|n_tasks|Error|Traceback" "$OUT/pipeline.log" | tail -8
ls "$OUT" | head
say "LB_REPRO_DONE $NAME"
