#!/bin/bash
# ★ 11/20 Pod(EGL・cuda・bf16 = 採点に近い形)で 1 つの構成を 5 条件で通す。対の比較は Pod の結果どうしで(Mac とは描画が違う)。
#   usage: nohup bash /root/sim/pq.sh <名> <サーバの置き場(/root/sim/pre からの相対)> <ポートの頭> > /root/sim/pq_<名>.out 2>&1 &   印 PQ_DONE
n=$1; export SUB=$2; pt=$3
W=/root/sim/pre/work; F=/root/sim/PARC2026_final/compe/t3/assets/init_files/libero_t3; M="--meta $W/t3_train/BENCH.json"
one() { nm=$1; bd=$2; id=$3; ep=$4; p=$5; shift 5; for k in 0 1; do bash /root/sim/podrun2.sh ${nm}_$k ${bd}_$k $id $ep $((p+k)) "$@" > /root/sim/out/${nm}_$k.out 2>&1 < /dev/null & done; }
fin() { echo "$(date +%H:%M) $1: $(grep -ah '合計' /root/sim/out/$1_?.out | tr '\n' ' ')"; }
# サーバ 1 つが GPU 5.7GB(Qwen 3 つ)→ 24GB では 4 つ並ばない(11/20 OOM)。1 条件 = 2 シャードずつ順に
one ${n}_c951 $W/t3sub/cs $W/t3_gtr_init_h 2 $pt $M --cond-hard --cond-seed 951; wait; fin ${n}_c951
one ${n}_u951 $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+2)) $M --cond-hard --cond-seed 951; wait; fin ${n}_u951
one ${n}_ccl $W/t3sub/cs $W/t3_gtr_init_h 2 $((pt+4)); wait; fin ${n}_ccl
one ${n}_ucl $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+6)); wait; fin ${n}_ucl
one ${n}_off951 $W/t3sub/offb $F 10 $((pt+8)) $M --cond-hard --cond-seed 951
wait; fin ${n}_off951
echo PQ_DONE $n
