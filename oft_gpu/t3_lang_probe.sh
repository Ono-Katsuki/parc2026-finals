#!/bin/bash
# ★ 11/02 T3 の物差しが本番を予測しない問題(ユーザーの指示)の切り分け。
#   本番の T3 の摂動は 位置・指示文・物体・組み合わせ(配布 config の PerturbationType、値は消してある)。手元の g60 は位置だけ試している。
#   g60(eval_r3t3m_box2.sh と同じ: 60 課題・学習外 init・--cond-hard 種 961)を指示文の言い換え(eval_t3_policy_lp.py の PARC_LANG_MODE、syn・polite を足した写し)で回し、
#   素の指示文(raw)からどれだけ落ちるかを見る。0 近くまで落ちれば、本番の 0 の主因は指示文。記録 records/2026-10-30/r3x.md。
#   usage: bash ~/r3x/t3_lang_probe.sh <ckpt dir> <名前> <raw|plain|pickup>... >> ~/data/parc/t3_lang_probe.log 2>&1
set -uo pipefail
CK=$1; NAME=$2; shift 2
K=/work/kit; P=$HOME/data/parc; OUT=$P/r3t3m_eval; PORT=${T3LP_PORT:-8652}; PY=$HOME/venv_parc/bin/python; S=/work/t3lp_srv_$NAME
say() { echo "$(date -u '+%m/%d %H:%M:%S') t3_lang_probe[$NAME]: $*"; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PARC_FIN=${PARC_FIN:-/work/finrepo}
[ -f "$CK/model.safetensors" ] || { say "★ $CK が無い"; exit 1; }
rm -rf "$S"; mkdir -p "$S/model_weights"
cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$CK" "$S/model_weights/policy"
ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$OUT/srv_lp_$NAME.log" 2>&1 ) &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv_lp_$NAME.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
for M in "$@"; do
  N=${NAME}_g60lang_$M
  [ -s "$OUT/$N.json" ] && grep -q DONE "$OUT/$N.done" 2>/dev/null && { say "$N は測り済み"; continue; }
  say "測る $N(PARC_LANG_MODE=$M)"
  ( cd "$K" && PARC_LANG_MODE=$M "$PY" work/eval_t3_policy_lp.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 --meta work/t3_grid/BENCH.json \
      --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init --out "$OUT/$N.json" > "$OUT/$N.log" 2>&1 )
  echo DONE > "$OUT/$N.done"
  say "  $N: $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT/$N.json" 2>&1 | tr '\n' ' ')"
done
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "T3_LANG_PROBE_DONE"
