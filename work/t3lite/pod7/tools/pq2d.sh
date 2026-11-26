#!/bin/bash
# ★ 11/20 19:10 pq2s.sh の「聞き直しあり」版(Pod・軌跡つき)。podrun3d.sh(T3_NOFIRE・T3_SHARE なし = Qwen 4 本・1 本 7.7GB)を使うので 1 条件(2 シャード)ずつ直列。
#   usage: nohup bash /root/sim/pq2d.sh <名> <サーバの置き場(/root/sim/pre からの相対)> <ポートの頭> <条件 ...> > /root/sim/pq_<名>.out 2>&1 &
#   条件 = c<種> u<種> off<種>(全重ね)・ccl ucl offcl(摂動なし)。出力 /root/sim/out/<名>_<条件>_<k>.json  印 PQ_DONE <名>
n=$1; export SUB=$2; pt=$3; shift 3; CS=("$@"); [ ${#CS[@]} = 0 ] && { echo "★ 条件が無い"; exit 1; }
W=/root/sim/pre/work; F=/root/sim/PARC2026_final/compe/t3/assets/init_files/libero_t3; M="--meta $W/t3_train/BENCH.json"
one() { nm=$1; bd=$2; id=$3; ep=$4; p=$5; shift 5; for k in 0 1; do bash /root/sim/podrun3d.sh ${nm}_$k ${bd}_$k $id $ep $((p+k)) "$@" > /root/sim/out/${nm}_$k.out 2>&1 < /dev/null & done; }
go() { case $1 in
  c[0-9]*) one ${n}_$1 $W/t3sub/cs $W/t3_gtr_init_h 2 $pt $M --cond-hard --cond-seed ${1:1} ;;
  u[0-9]*) one ${n}_$1 $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+2)) $M --cond-hard --cond-seed ${1:1} ;;
  off[0-9]*) one ${n}_$1 $W/t3sub/offb $F 10 $((pt+8)) $M --cond-hard --cond-seed ${1:3} ;;
  ccl) one ${n}_ccl $W/t3sub/cs $W/t3_gtr_init_h 2 $((pt+4)) ;;
  ucl) one ${n}_ucl $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+6)) ;;
  offcl) one ${n}_offcl $W/t3sub/offb $F 10 $((pt+10)) ;;
  *) echo "★ 知らない条件 $1"; exit 1 ;; esac; }
fin() { echo "$(date +%H:%M) $1: $(grep -ah '合計' /root/sim/out/$1_?.out | tr '\n' ' ')"; }
for a in "${CS[@]}"; do
  go $a; wait; fin ${n}_$a
  grep -l "サーバが起動せず停止" /root/sim/out/${n}_${a}_?.out 2>/dev/null | sed 's/^/★ 起動せず /'
  grep -l "out of memory" /root/sim/out/${n}_*.srv 2>/dev/null | sed 's/^/★ OOM /'; done
echo PQ_DONE $n
