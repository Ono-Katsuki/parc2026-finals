#!/bin/bash
# ★ 11/02 T3 の切り分け: r3t3m2 は「学習に使った初期状態」なら解けるのか(暗記できていないのか、初めての初期状態で崩れるのか)。記録 records/2026-10-30/r3x.md。
#   g60 は「学習した課題 × 学習していない初期状態 × 見た目の摂動 3 重ね」。ここでは初期状態だけを学習のものにする:
#   box の深さの回 d6 の掃引 a(pool_t3g1101_d6a)で手本ができた課題を、その手本の初期状態(~/data/parc/t3_grid_init_d6 の init 0)で、
#   学習の手本と同じく見た目の摂動を全部重ねて(--cond-hard、種 961 = g60 と同じ)測る。
#   読み方: g60 より大きく高い → 暗記はできていて初めての初期状態で崩れる(深さ・DAgger の方向)/ g60 並み → 暗記そのものができていない(1 課題 1 本の暗記へ)。
#   usage: bash ~/r3x/t3_diag.sh [ckpt 既定 /work/pi/runs/pi_r3t3m2/ckpt_40000] [課題数 既定 30] >> ~/data/parc/t3_diag.log 2>&1
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_parc/bin/python
CK=${1:-/work/pi/runs/pi_r3t3m2/ckpt_40000}; N=${2:-30}; PORT=${T3DIAG_PORT:-8655}
NAME=$(basename "$(dirname "$CK")" | sed 's/^pi_//')_$(basename "$CK" | sed 's/ckpt_//')
OUT=$P/r3t3m_eval/${NAME}_diag.json; S=/work/t3_diag_srv; B=/work/t3_diag_bddl; INIT=$P/t3_grid_init_d6
say() { echo "$(date -u '+%m/%d %H:%M') t3_diag: $*"; }
# ★ 11/02 印 /work/.skip_t3_diag があれば測らずに終わる(切り分けは ckpt 選びに使わない。T1・T2 の memG と重なると GPU が 96GB 前後になるため)
[ -f /work/.skip_t3_diag ] && { say "飛ばす($NAME、/work/.skip_t3_diag)"; echo "T3_DIAG_DONE $NAME(飛ばした)"; exit 0; }
[ -f "$CK/model.safetensors" ] || { say "★ $CK が無い"; exit 1; }
[ -d "$INIT" ] && [ -d "$P/pool_t3g1101_d6a" ] || { say "★ $INIT か pool_t3g1101_d6a が無い"; exit 1; }
rm -rf "$B"; mkdir -p "$B" "$P/r3t3m_eval"
"$PY" - "$P/pool_t3g1101_d6a" "$INIT" "$K/work/t3_grid" "$B" "$N" <<'PYS' || { say "★ 課題を選べない"; exit 1; }
import os, random, sys
from pathlib import Path
pool, init, grid, out, n = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
ts = sorted({f.split("__")[0] for f in os.listdir(pool) if f.endswith(".npz")})
ts = [t for t in ts if (init / f"{t}.pruned_init").exists() and (grid / f"{t}.bddl").exists()]
random.Random(1102).shuffle(ts)
for t in ts[:n]:
    os.symlink(grid / f"{t}.bddl", out / f"{t}.bddl")
print(f"  課題 {min(n, len(ts))} / 候補 {len(ts)}")
PYS
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
until [ "$(gpu_free)" -ge "${T3DIAG_NEED:-20000}" ]; do sleep 60; done   # 学習 3 本 + 評価と重ねて OOM にしない
rm -rf "$S"; mkdir -p "$S/model_weights"
cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$CK" "$S/model_weights/policy"
ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$P/srv_t3diag.log" 2>&1 ) &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$P/srv_t3diag.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
say "測る $NAME(学習の初期状態 × 摂動 3 重ね、$(ls "$B" | wc -l) 課題)"
( cd "$K" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus \
      PYTHONUNBUFFERED=1 MPLBACKEND=Agg PARC_FIN=/work/finrepo && \
  "$PY" work/eval_t3_policy.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 --meta work/t3_grid/BENCH.json \
    --bddl-dir "$B" --episodes 1 --cond-hard --cond-seed 961 --init-dir "$INIT" --out "$OUT" > "$P/t3_diag_eval.log" 2>&1 )
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "  $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT" 2>&1 | tr '\n' ' ')"
say "T3_DIAG_DONE $NAME"
