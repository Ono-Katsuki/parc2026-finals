#!/bin/bash
# ★ 11/20 12:50 pq.sh の 2 条件並走版(Pod)。サーバを T3_SHARE(同じ重みの Qwen を 1 つに共有・聞き直しなしなので 4 本目を読まない = 測定専用)で起こし、1 本 7.7GB → 約 4.5GB。4 本並べて 2 条件ずつ。
#   対の比較は Pod の結果どうしで。usage: nohup bash /root/sim/pq2.sh <名> <サーバの置き場(/root/sim/pre からの相対)> <ポートの頭> [条件 ...] > /root/sim/pq_<名>.out 2>&1 &
#   条件 = c951 u951 ccl ucl off951(既定は全部。2 つずつ並走)   印 PQ_DONE <名>
n=$1; export SUB=$2; pt=$3; shift 3; CS=("$@"); [ ${#CS[@]} = 0 ] && CS=(c951 u951 ccl ucl off951)
W=/root/sim/pre/work; F=/root/sim/PARC2026_final/compe/t3/assets/init_files/libero_t3; M="--meta $W/t3_train/BENCH.json"
one() { nm=$1; bd=$2; id=$3; ep=$4; p=$5; shift 5; for k in 0 1; do bash /root/sim/podrun3t.sh ${nm}_$k ${bd}_$k $id $ep $((p+k)) "$@" > /root/sim/out/${nm}_$k.out 2>&1 < /dev/null & done; }
go() { case $1 in
  c951) one ${n}_c951 $W/t3sub/cs $W/t3_gtr_init_h 2 $pt $M --cond-hard --cond-seed 951 ;;
  u951) one ${n}_u951 $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+2)) $M --cond-hard --cond-seed 951 ;;
  ccl) one ${n}_ccl $W/t3sub/cs $W/t3_gtr_init_h 2 $((pt+4)) ;;
  ucl) one ${n}_ucl $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+6)) ;;
  off951) one ${n}_off951 $W/t3sub/offb $F 10 $((pt+8)) $M --cond-hard --cond-seed 951 ;;
  *) echo "★ 知らない条件 $1"; exit 1 ;; esac; }
fin() { echo "$(date +%H:%M) $1: $(grep -ah '合計' /root/sim/out/$1_?.out | tr '\n' ' ')"; }
i=0; while [ $i -lt ${#CS[@]} ]; do a=${CS[$i]}; b=${CS[$((i+1))]}
  go $a; [ -n "$b" ] && { sleep 40; go $b; }; wait; fin ${n}_$a; [ -n "$b" ] && fin ${n}_$b
  grep -l "out of memory" /root/sim/out/${n}_*.srv 2>/dev/null | sed 's/^/★ OOM /'; i=$((i+2)); done
echo PQ_DONE $n
