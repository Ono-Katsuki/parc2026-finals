#!/bin/bash
# ★ 11/04 Pod(EGL = box と同じ描画)で memG を測る(ユーザーの指示: Mac は T1 の照明 54 課題を真っ黒に描き、どちらも失敗するので測れない)。
#   memG = 一覧の 400 課題 × 1 本・init 0・seed 42・固定ノイズ PARC_GOLDEN=0・env なしのサーバ(dag_t2_roll.sh の収集と同じ組)。
#   usage: pod_memg.sh <名前> <policy dir> <課題一覧> [サーバ本数 2] [ポートの先頭 8590]   → $P/results/memg_<名前>/(DONE を付ける)
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python
NAME=$1; POL=$2; TF=$3; NS=${4:-2}; PORT0=${5:-8590}
OUT=$P/results/memg_$NAME; W=/work/memg_$NAME
say() { echo "$(date -u '+%m/%d %H:%M:%S') pod_memg[$NAME]: $*"; }
[ -f $OUT/DONE ] && { say "測り済み"; exit 0; }
[ -f $POL/model.safetensors ] || { say "★ $POL が無い"; exit 1; }
[ "$(grep -c . $TF)" = 400 ] || { say "★ $TF が 400 行でない"; exit 1; }
export ROOT=/work MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus \
       OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $OUT $W; rm -f $W/shard_*.txt
awk -v n=$NS -v d=$W/shard_ '{ print > (d (NR-1) % n ".txt") }' $TF
SP=(); CP=()
for k in $(seq 0 $((NS - 1))); do
  sd=$W/srv_$k; rm -rf $sd; mkdir -p $sd/model_weights
  cp $K/finals_pi/policy_server.py $sd/; ln -s $K/finals_pi/vendor $sd/vendor; ln -s $POL $sd/model_weights/policy; ln -s $K/finals_pi/model_weights/hf_cache $sd/model_weights/hf_cache
  ( cd $sd && exec env -i HOME=$HOME PATH=/usr/bin:/bin PARC_GOLDEN=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY policy_server.py --port $((PORT0 + k)) ) > $W/srv_$k.log 2>&1 &
  SP+=($!)
done
for k in $(seq 0 $((NS - 1))); do
  for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$((PORT0 + k))/health && break; grep -q Traceback $W/srv_$k.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$((PORT0 + k))/health || { say "★ サーバ $k が起動しない"; tail -3 $W/srv_$k.log; kill ${SP[@]} 2>/dev/null; exit 1; }
done
say "測る: $(grep -c . $TF) 課題 × 1 本(サーバ $NS 本)"; t0=$(date +%s)
for pass in 1 2 3; do   # ★ 11/21 収集は、サーバへの接続が 1 回切れるとシャードごと終わる(r3t1rt 7k で 200 中 79 本で停止)→ 欠けがあれば同じ組で取り直す。取れている課題は collect_dpo が飛ばす
CP=()
for k in $(seq 0 $((NS - 1))); do
  env PARC_EVAL=1 PARC_REC_JOINT=1 PARC_POLICY_URL=http://127.0.0.1:$((PORT0 + k)) PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 \
      PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file PARC_TC=$K/work/evalcfg/tc.json PARC_TASKS=$W/shard_$k.txt PARC_OUT=$OUT \
      PARC_MODEL_PATH=$POL PARC_MODEL_ID=$NAME PARC_T1_TASKS_CSV=$W/t1csv_$k.csv \
      $PY $K/work/collect_dpo.py 1 $(grep -c . $W/shard_$k.txt) >> $W/col_$k.log 2>&1 &
  CP+=($!)
done
for p in ${CP[@]}; do wait $p; done
got=$(ls $OUT/*.npz 2>/dev/null | wc -l); [ "$got" -ge 400 ] && break
say "回 $pass: $got / 400 → 欠けを取り直す"
done
kill ${SP[@]} 2>/dev/null; wait 2>/dev/null
got=$(ls $OUT/*.npz 2>/dev/null | wc -l)
say "結果 $got / 400($(( ($(date +%s) - t0) / 60 )) 分)"
[ "$got" -ge 380 ] && touch $OUT/DONE || say "★ 欠けが多い → DONE を付けない"
