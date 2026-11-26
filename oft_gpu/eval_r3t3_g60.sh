#!/bin/bash
# ★ 11/01 OFT の T3 の最終(r3t3g 72k)を物差し g60 で測る(r3t3m の事前の判定の相手。records/2026-10-30/r3x.md)。
#   eval_r3t3_box.sh が最終 ckpt の u40・cond3 を測り終えた(R3T3_BOX_DONE)後、その焼き上がり /work/r3t3_srv(サーバ・重み)をそのまま使う。
#   物差しは eval_r3t3m_box.sh の g60 と同じ引数(--meta work/t3_grid/BENCH.json --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961
#   --init-dir /work/t3_g60_init)。結果 ~/data/parc/r3t3_box/r3t3g_<step>_g60.json。
#   usage: setsid nohup bash ~/r3x/eval_r3t3_g60.sh >> ~/data/parc/r3t3_box.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=$P/r3t3_box; S=/work/r3t3_srv; PORT=${R3T3_EVAL_PORT:-8033}; PY=$HOME/venv_parc/bin/python
LEG=${R3T3_LEG:-r3t3g}; FINAL=${R3T3_FINAL:-72000}; NEED=${R3T3_EVAL_GPU_MIB:-22000}
say() { echo "$(date '+%m/%d %H:%M') r3t3_g60: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PARC_FIN=${PARC_FIN:-/work/finrepo}
say "待機: r3t3_box.log の R3T3_BOX_DONE(最終 $FINAL の u40・cond3 の後)と物差し g60"
until grep -q R3T3_BOX_DONE "$P/r3t3_box.log" 2>/dev/null && grep -qx "$FINAL" "$OUT/done.txt" 2>/dev/null && [ -d /work/t3_g60_init ]; do sleep 120; done
[ -f "$S/policy_server.py" ] && [ -d "$S/model_weights/policy" ] || { say "★ $S に最終の焼き上がりが無い"; exit 1; }
name=${LEG}_${FINAL}_g60
[ -s "$OUT/$name.json" ] && { say "$name は測り済み"; exit 0; }
busy() { local pt; for pt in "$PORT" 8650 8590; do curl -s -o /dev/null -m 2 "http://127.0.0.1:$pt/" && return 0; done; return 1; }
until [ "$(gpu_free)" -ge "$NEED" ] && ! busy; do sleep 60; done
( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" policy_server.py --port "$PORT" > "$OUT/srv_$name.log" 2>&1 ) &
sp=$!
for i in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv_$name.log" && { say "★ サーバ起動失敗"; kill "$sp"; exit 1; }; sleep 5; done
( cd "$K" && "$PY" work/eval_t3_policy.py --meta work/t3_grid/BENCH.json --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 \
    --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 )
say "  $name: $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT/$name.json" 2>&1 | tr '\n' ' ')"
kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
say "R3T3_G60_DONE"
