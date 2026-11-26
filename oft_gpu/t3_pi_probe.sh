#!/bin/bash
# ★ 11/01 π(素の pi05_libero)は T3 格子の手本 0 本のマスを解けるか(ユーザーの指示)。記録 records/2026-10-30/r3x.md。
#   先生(teacher_x)は残りのマスで試行の 1% 前後しか当たらない。T2 の穴では π が先生の解けなかった課題の半分を埋めた(10/31 朝)。
#   ここでは成否だけ測る(手本は保存しない)。当たるなら次の箱で、成功を手本として保存する形にする。
#   課題 = box の PASS=5 で init が作れた課題(/work/t3_grid_init_p5_s0、手本 0 本のマス)から N 課題・1 回ずつ。指示文は bddl のまま。
#   サーバ = finals_pi(env なし・ノイズは毎回 = 試行ごとに違う)、モデル = /work/kit/finals_pi/model_weights/policy(素)。
#   評価 = eval_t3_policy.py(contact guard = 公式と同じ成功判定、128×128)。
#   他の評価と重ねない: r3t2m の 100k の評価(memG の印)と T3 の box 評価(done.txt に 1 本)を待ち、GPU の空き 22GB・評価サーバのポートが空いてから。
#   UNTIL(既定 21:45 UTC = セッションの上限の約 1 時間前)を過ぎたら始めない。
#   usage: setsid nohup bash ~/r3x/t3_pi_probe.sh >> ~/data/parc/t3_pi_probe.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=$P/t3_pi_probe; mkdir -p "$OUT"
PORT=${PORT:-8590}; N=${N:-60}; UNTIL=${UNTIL:-$(date -d '2026-10-31 21:45 UTC' +%s)}
say() { echo "$(date '+%m/%d %H:%M') t3_pi_probe: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
busy() { local pt; for pt in 8033 8460 8461 8462 8570 8571 8572; do curl -s -o /dev/null -m 2 "http://127.0.0.1:$pt/" && return 0; done; return 1; }
late() { [ "$(date +%s)" -ge "$UNTIL" ]; }
say "待機: r3t2m 100k の memG と T3 の box 評価 1 本・GPU の空き 22GB"
until [ -f "$P/stamps/r3e_r3t2mc100000_memG" ] && [ -s "$P/r3t3_box/done.txt" ]; do late && { say "★ 時間切れ(始めない)"; exit 0; }; sleep 120; done
until [ "$(gpu_free)" -ge 22000 ] && ! busy; do late && { say "★ 時間切れ(始めない)"; exit 0; }; sleep 60; done
SUB=/work/t3_pi_probe_bddl; rm -rf "$SUB"; mkdir -p "$SUB"
ls /work/t3_grid_init_p5_s0 | sed 's/\.pruned_init$//' | sort | awk -v n="$N" 'BEGIN{srand(11)} {print rand() "\t" $0}' | sort | head -"$N" | cut -f2 \
  | while read -r t; do [ -f "$K/work/t3_grid/$t.bddl" ] && ln -s "$K/work/t3_grid/$t.bddl" "$SUB/"; done
say "課題 $(ls "$SUB" | wc -l)・GPU の空き $(gpu_free) MiB → π のサーバ(${PORT})"
D=/work/t3_pi_probe_srv; rm -rf "$D"; mkdir -p "$D/model_weights"
cp "$K/finals_pi/policy_server.py" "$D/"; ln -s "$K/finals_pi/vendor" "$D/vendor"; ln -s "$K/finals_pi/model_weights/policy" "$D/model_weights/policy"
ln -s "$K/finals_pi/model_weights/hf_cache" "$D/model_weights/hf_cache"
( cd "$D" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$OUT/srv.log" 2>&1 ) &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
( cd "$K" && MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 PARC_FIN=/work/finrepo "$HOME/venv_parc/bin/python" work/eval_t3_policy.py --meta work/t3_grid/BENCH.json \
    --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 --bddl-dir "$SUB" --episodes 1 --init-dir /work/t3_grid_init_p5_s0 \
    --out "$OUT/probe.json" > "$OUT/probe.log" 2>&1 )
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "結果: $(cd "$K" && "$HOME/venv_parc/bin/python" work/r3_eval_summary.py "$OUT/probe.json" 2>&1 | tr '\n' ' ')"
grep -a "^\[" "$OUT/probe.log" | tail -2
say "T3_PI_PROBE_DONE"
