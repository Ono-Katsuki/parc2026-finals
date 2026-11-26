#!/bin/bash
# ★ 11/20 16:55 pq2t.sh の「種を選べる」版(Pod・軌跡つき・測定専用の旗 T3_SHARE)。pq2t.sh は走っている台本が使うので触らず、写しを作る。
#   きっかけ: 部品の採否を全部 種 951 の厳密な対だけで決めていた。摂動なしで候補 kzp が掴みを 5 本落としたので、別の種で積み上げが再現するかを確かめる。
#   usage: nohup bash /root/sim/pq2s.sh <名> <サーバの置き場(/root/sim/pre からの相対)> <ポートの頭> <条件 ...> > /root/sim/pq_<名>.out 2>&1 &
#   条件 = c<種> u<種>(全重ね。例 c952 u952)・ccl ucl(摂動なし)。2 つずつ並走。出力 /root/sim/out/<名>_<条件>_<k>.json  印 PQ_DONE <名>
n=$1; export SUB=$2; pt=$3; shift 3; CS=("$@"); [ ${#CS[@]} = 0 ] && { echo "★ 条件が無い"; exit 1; }
W=/root/sim/pre/work; M="--meta $W/t3_train/BENCH.json"
one() { nm=$1; bd=$2; id=$3; ep=$4; p=$5; shift 5; for k in 0 1; do bash /root/sim/podrun3t.sh ${nm}_$k ${bd}_$k $id $ep $((p+k)) "$@" > /root/sim/out/${nm}_$k.out 2>&1 < /dev/null & done; }
go() { case $1 in
  c[0-9]*) one ${n}_$1 $W/t3sub/cs $W/t3_gtr_init_h 2 $pt $M --cond-hard --cond-seed ${1:1} ;;
  u[0-9]*) one ${n}_$1 $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+2)) $M --cond-hard --cond-seed ${1:1} ;;
  ccl) one ${n}_ccl $W/t3sub/cs $W/t3_gtr_init_h 2 $((pt+4)) ;;
  ucl) one ${n}_ucl $W/t3sub/g17_u40 $W/t3_u55_init_h 2 $((pt+6)) ;;
  *) echo "★ 知らない条件 $1"; exit 1 ;; esac; }
fin() { echo "$(date +%H:%M) $1: $(grep -ah '合計' /root/sim/out/$1_?.out | tr '\n' ' ')"; }
i=0; while [ $i -lt ${#CS[@]} ]; do a=${CS[$i]}; b=${CS[$((i+1))]}
  go $a; [ -n "$b" ] && { sleep 40; go $b; }; wait; fin ${n}_$a; [ -n "$b" ] && fin ${n}_$b
  grep -l "out of memory" /root/sim/out/${n}_*.srv 2>/dev/null | sed 's/^/★ OOM /'; i=$((i+2)); done
echo PQ_DONE $n
