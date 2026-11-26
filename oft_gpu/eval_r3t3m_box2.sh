#!/bin/bash
# ★ 11/01 r3t3m(T3 の手本を全部覚えた π)の ckpt を T3 で測る。t3_pi_probe.sh と同じサーバ(finals_pi、env なし)+ 固定ノイズ(PARC_GOLDEN=0、
#   π のサーバは /reset の seed を捨てる → ckpt を比べるときはノイズを固定する、r3t1m と同じ)。記録 records/2026-10-30/r3x.md。
#   物差し(ckpt ごと): g60 = 手本のあるマス 60 課題 × 学習に使っていない init × 照明/背景+カメラ+ノイズ全部(r3t3m_ruler.sh)
#                      cond3 = R2 で被覆した 40 課題・3 重ね・学習外 init(eval_r3t3_box.sh と同じ)。最終 ckpt だけ u40(学習外 40 課題 × 2)も。
#   素の π(v044)も最初に同じ物差しで(基準)。ほかの評価と重ねない: OFT の T3 評価(8033)・r3t2m の評価レーン(8460〜)・π の probe(8590)。
#   結果 ~/data/parc/r3t3m_eval/<名前>.json・.log、要約は標準出力(~/data/parc/r3t3m_eval.log)。
#   usage: setsid nohup bash ~/r3x/eval_r3t3m_box.sh >> ~/data/parc/r3t3m_eval.log 2>&1 < /dev/null &
# ★ 11/02 第 2 版(eval_r3t3m_box2.sh、R3 の最後の box): 学習 3 本(57GB)に評価サーバ 2 本(各 10〜18GB)が重なると 96GB に迫り学習が OOM で落ちうる
#   → T2 の評価レーン(8471)・T3 の切り分け(8655)・提出物の確かめ(8931・8941・8495・8496)・T1 の評価(8560・8561)が動いている間は始めない、
#   GPU の空きの既定 26GB。40k・60k・80k・100k・最終の ckpt では続けて t3_diag.sh(学習の初期状態 × 摂動 3 重ね、30 課題)も測る。
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=$P/r3t3m_eval; mkdir -p "$OUT"
TAG=${R3T3M_TAG:-r3t3m}; RUN=/work/pi/runs/pi_$TAG; S=/work/r3t3m_srv; PORT=${R3T3M_EVAL_PORT:-8650}; PY=$HOME/venv_parc/bin/python
# ★ 11/01 済みの印は TAG ごと(r3t3m2 の ckpt_10000 を r3t3m の「10000」で飛ばさない)。素の π の基準は done.txt の 1 回だけ
DONE=$OUT/done.txt; [ "$TAG" = r3t3m ] || DONE=$OUT/done_$TAG.txt; touch "$DONE" "$OUT/done.txt"
NEED=${R3T3M_EVAL_GPU_MIB:-26000}; FINAL=${R3T3M_FINAL:-0}
say() { echo "$(date '+%m/%d %H:%M') r3t3m_eval: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PARC_FIN=${PARC_FIN:-/work/finrepo}
for f in work/t3_u55 work/t3_u55_init work/t3_cond3 work/t3_cond3_init work/t3_train/BENCH.json work/t3_grid/BENCH.json work/eval_t3_policy.py \
         work/r3_eval_summary.py finals_pi/policy_server.py finals_pi/vendor finals_pi/model_weights/hf_cache; do
  [ -e "$K/$f" ] || { say "★ $K/$f が無い → 止める"; exit 1; }
done
[ -s "$P/r3t3m_g60.txt" ] && [ -d /work/t3_g60_init ] || { say "★ 物差し g60 が無い(r3t3m_ruler.sh が先)"; exit 1; }
busy() { local pt; for pt in ${R3T3M_BUSY_PORTS:-8033 8590 8591 8471 8655 8931 8941 8495 8496 8560 8561}; do curl -s -o /dev/null -m 2 "http://127.0.0.1:$pt/" && return 0; done; return 1; }   # GPU の空きは NEED で見る(r3t2m の評価レーンとは並べてよい)
window_ok() { [ "$(gpu_free)" -ge "$NEED" ] && ! busy; }
run() {   # run <ckpt dir> <名前> <eval_t3_policy の追加引数...>
  local ck=$1 name=$2 i sp; shift 2
  [ -s "$OUT/$name.json" ] && { say "  $name は測り済み"; return 0; }
  until window_ok; do sleep 60; done
  rm -rf "$S"; mkdir -p "$S/model_weights"
  cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$ck" "$S/model_weights/policy"
  ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$OUT/srv_$name.log" 2>&1 ) &
  sp=$!
  for i in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv_$name.log" && { say "★ $name のサーバ起動失敗"; kill "$sp" 2>/dev/null; return 1; }; sleep 5; done
  ( cd "$K" && "$PY" work/eval_t3_policy.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 "$@" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 )
  say "  $name: $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT/$name.json" 2>&1 | tr '\n' ' ')"
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null; sleep 5
}
measure() {   # measure <ckpt dir> <名前> [u40]
  run "$1" "${2}_g60" --meta work/t3_grid/BENCH.json --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init
  run "$1" "${2}_cond3" --meta work/t3_train/BENCH.json --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init
  [ "${3:-}" = u40 ] && run "$1" "${2}_u40" --meta work/t3_train/BENCH.json --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init
  command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
}
grep -qx base "$OUT/done.txt" || { say "素の π(v044)を同じ物差しで(基準)"; measure "$K/finals_pi/model_weights/policy" pibase u40; echo base >> "$OUT/done.txt"; }
say "待機: $RUN の ckpt"
while :; do
  for d in "$RUN"/ckpt_* "$RUN/checkpoint"; do
    [ -f "$d/model.safetensors" ] || continue
    case $d in */checkpoint) n=final;; *) n=${d##*_};; esac
    grep -qx "$n" "$DONE" && continue
    sleep 90   # 書き終わりを待つ
    if [ "$n" = final ]; then measure "$d" "${TAG}_final" u40; else measure "$d" "${TAG}_$n"; fi
    case $n in 40000|60000|80000|100000|final)   # 切り分け: 学習の初期状態 × 摂動 3 重ね(t3_diag.sh)
      until window_ok; do sleep 60; done; bash ~/r3x/t3_diag.sh "$d" 30 >> "$P/t3_diag.log" 2>&1;; esac
    [ -s "$OUT/${TAG}_${n}_g60.json" ] && echo "$n" >> "$DONE"
  done
  grep -qx final "$DONE" && break
  sleep 300
done
say "R3T3M_EVAL_DONE"
