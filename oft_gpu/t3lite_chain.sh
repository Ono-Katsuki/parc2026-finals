#!/bin/bash
# ★ 11/02 T3 の小さいモデル(oft_gpu/t3lite.py)を 抽出 → 学習 → サーバ → g60・cond3(評価レーンと同じ設定)で通す。記録 records/2026-10-30/r3x.md。
#   usage: setsid nohup bash ~/r3x/t3lite_chain.sh >> ~/data/parc/t3lite.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=/work/t3lite; PORT=${T3LITE_PORT:-8670}; PYP=$HOME/venv_parc/bin/python; PYI=$HOME/venv_pi/bin/python
say() { echo "$(date -u '+%m/%d %H:%M:%S') t3lite: $*"; }
export HF_HOME=/work/hf HF_HUB_CACHE=/work/hf TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT" "$P/r3t3m_eval"
[ -s "$OUT/feats.pt" ] || { say "抽出"; "$PYI" ~/r3x/t3lite.py feats --out "$OUT" --stride "${T3LITE_STRIDE:-3}" --workers "${T3LITE_WORKERS:-6}" || { say "★ 抽出に失敗"; exit 1; }; }
[ -s "$OUT/head.pt" ] || { say "学習"; "$PYI" ~/r3x/t3lite.py train --out "$OUT" --epochs "${T3LITE_EPOCHS:-15}" || { say "★ 学習に失敗"; exit 1; }; }
say "サーバ(ポート $PORT)"
"$PYI" ~/r3x/t3lite.py serve --out "$OUT" --port "$PORT" > "$P/t3lite_srv.log" 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; grep -q Traceback "$P/t3lite_srv.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg PARC_FIN=/work/finrepo
for R in g60 cond3; do
  N=t3lite_$R
  case $R in
    g60) A="--meta work/t3_grid/BENCH.json --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init";;
    cond3) A="--meta work/t3_train/BENCH.json --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init";;
  esac
  say "測る $N"
  ( cd "$K" && "$PYP" work/eval_t3_policy.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 $A --out "$P/r3t3m_eval/$N.json" > "$P/r3t3m_eval/$N.log" 2>&1 )
  say "  $N: $(cd "$K" && "$PYP" work/r3_eval_summary.py "$P/r3t3m_eval/$N.json" 2>&1 | tr '\n' ' ')"
done
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "T3LITE_DONE"
