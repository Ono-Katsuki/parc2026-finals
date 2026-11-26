#!/bin/bash
# ★ 11/02 夜 r3t2m4 の最終 ckpt を box で memG(今朝の 80k = 316 と同じ機種・同じ組: r3t2m3_memE 400 課題 × init 0・seed 42・PARC_GOLDEN=0)。
#   ユーザーは就寝。Mac の memG は 1 本約 4 時間で最終の結果が朝 10 時(JST)になるため、学習後の box の空き時間(19:55〜20:40)に 3 並列で先に測る。
#   設定は ruler_eval.sh memG と同じ(サーバは finals_pi/policy_server.py を env -i + PARC_GOLDEN=0、collect_dpo)。課題を 3 つに分け、サーバも 3 本。
#   締め切り(既定 20:40 UTC)で打ち切り、途中でも 80k(results/r3_r3t2m3c80000_memG)と対で比べる。記録 records/2026-10-30/r3x.md。
#   usage: setsid nohup bash ~/r3x/t2m4/eval_final_box.sh [締め切り epoch] >> ~/data/parc/eval_final_box.log 2>&1 < /dev/null &
set -uo pipefail
TAG=r3t2m4; N=41000; NAME=${TAG}c$N; CK=/work/pi/runs/pi_$TAG/checkpoint
DL=${1:-$(date -u -d '2026-11-02 20:40' +%s)}
K=/work/kit; P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python; TF=$P/r3t2m3_memE.txt
OUT=/work/memg_$NAME; RES=$P/results/r3_${NAME}_memG; NP=${EVAL_PAR:-3}
say() { echo "$(date -u '+%m/%d %H:%M:%S') eval_final_box[$NAME]: $*"; }
say "待つ: 学習の終わり(印 p20_r3_$TAG)"
until [ -f "$P/stamps/p20_r3_$TAG" ]; do [ "$(date +%s)" -ge "$DL" ] && { say "★ 締め切りまでに学習が終わらない → 測らない"; exit 1; }; sleep 30; done
[ -f "$CK/model.safetensors" ] || { say "★ $CK が無い"; exit 1; }
[ "$(grep -c . "$TF")" = 400 ] || { say "★ $TF が 400 行でない"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT/parts"
split -n l/$NP -d "$TF" "$OUT/parts/t"
SPS=""
for i in $(seq 0 $((NP - 1))); do
  port=$((8561 + i)); S=/work/srv_memg_${NAME}_$i
  rm -rf "$S"; mkdir -p "$S/model_weights"
  cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$CK" "$S/model_weights/policy"
  ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$PY" policy_server.py --port "$port" > "$OUT/srv_$i.log" 2>&1 ) &
  SPS="$SPS $!"
done
for i in $(seq 0 $((NP - 1))); do
  port=$((8561 + i))
  for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$port/health" && break; grep -q Traceback "$OUT/srv_$i.log" && { say "★ サーバ $i 起動失敗"; kill $SPS; exit 1; }; sleep 5; done
done
say "測る: 400 課題を $NP 本に分けて(締め切り $(date -u -d @"$DL" +%H:%M))"
CPS=""
for i in $(seq 0 $((NP - 1))); do
  port=$((8561 + i)); tf=$(ls "$OUT/parts"/t* | sed -n "$((i + 1))p"); nt=$(grep -c . "$tf"); mkdir -p "$OUT/res_$i"
  ( cd "$K" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="/work/LIBERO-plus:$K" PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 && \
    exec env PARC_EVAL=1 PARC_POLICY_URL="http://127.0.0.1:$port" PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
      PARC_TC="$K/work/evalcfg/tc.json" PARC_TASKS="$tf" PARC_OUT="$OUT/res_$i" PARC_MODEL_PATH="$CK" PARC_T1_TASKS_CSV="/work/pi/t1csv_memg_${NAME}_$i.csv" \
      "$PY" work/collect_dpo.py 1 "$nt" ) > "$OUT/col_$i.log" 2>&1 &
  CPS="$CPS $!"
done
while :; do
  alive=0; for c in $CPS; do kill -0 "$c" 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break
  [ "$(date +%s)" -ge "$DL" ] && { say "★ 締め切り → 打ち切る"; kill $CPS 2>/dev/null; sleep 5; break; }
  sleep 30
done
kill $SPS 2>/dev/null; wait 2>/dev/null
rm -rf "$RES"; mkdir -p "$RES"; for i in $(seq 0 $((NP - 1))); do cp "$OUT/res_$i"/*.npz "$RES/" 2>/dev/null; done
got=$(ls "$RES"/*.npz 2>/dev/null | wc -l); say "結果 $got / 400 課題"
[ "$got" -ge 380 ] && touch "$RES/DONE"
"$HOME/venv_parc/bin/python" ~/r3x/pair_compare.py "$RES" "$P/results/r3_r3t2m3c80000_memG" "$TF" --names "$NAME,80k" 2>&1 | tail -8 | tee "$P/memg_${NAME}_vs_80k.txt"
say "EVAL_FINAL_BOX_DONE"
