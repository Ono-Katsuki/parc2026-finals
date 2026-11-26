#!/bin/bash
# ★ 11/04 先生の追加(dag_t2_roll.sh の feeder は 1 つの job を 3 本に分け、全部終わるまで次へ進まない → 遅い 1 本が残ると 2 本が遊び、積み残しが増えた)。
#   新しい job から逆順に、.done も .claim2 も無いものを取り、TX 本(既定 6)で分けて先生 v1 → .done。feeder(古い順)と重なるのは真ん中の 1 job ほど(重なっても同じ手本を作り直すだけ)。
#   TX_UNTIL(epoch 秒)を過ぎたら新しい job を取らない。usage: setsid nohup bash ~/r3x/pod1103/teacher_extra.sh >> ~/data/parc/teacher_extra.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PYC=$HOME/venv_parc/bin/python; Q=$P/dag_t2q; OUT=$P/r3gen/dagt2_roll; TO=$P/r3gen/dagt2_tchr_roll
TX=${TX:-6}; UNTIL=${TX_UNTIL:-9999999999}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
say() { echo "$(date -u '+%m/%d %H:%M') teacher_extra: $*"; }
while [ "$(date +%s)" -lt "$UNTIL" ]; do
  j=""
  for f in $(ls -r "$Q"/job_*.txt 2>/dev/null); do [ -e "${f%.txt}.done" ] && continue; mkdir "${f%.txt}.claim2" 2>/dev/null && { j=$f; break; }; done
  if [ -z "$j" ]; then [ -e /work/dag_t2/worker_0.exit ] && [ "$(ls /work/dag_t2/worker_*.exit 2>/dev/null | wc -l)" -ge 4 ] && break; sleep 120; continue; fi
  n=$(grep -c . "$j"); say "$(basename "$j") $n 課題(TX $TX)"
  if [ "$n" -gt 0 ]; then
    tp=()
    for i in $(seq 0 $((TX - 1))); do
      ( cd $K && exec env PARC_FIN=/nonexistent_fin nice -n 10 $PYC work/teacher/teacher_v1.py --pool-dirs $OUT --tasks-file "$j" \
          --no-ruler-skip --prefix-img --allow-replay-mismatch --replay-tol 0.02 --per-base 1000 --min-bright 0 --backs 15,35,70 --out $TO \
          --workdir /work/tv1_wd_dagt2x_$i --shard "$i/$TX" ) >> $P/r3tchr_dagt2x_$i.log 2>&1 < /dev/null & tp+=($!)
    done
    for p in "${tp[@]}"; do wait "$p"; done
  fi
  touch "${j%.txt}.done"; say "$(basename "$j") おわり(成功の手本 計 $(ls $TO | grep -c 'npz$'))"
done
say "TEACHER_EXTRA_DONE"
