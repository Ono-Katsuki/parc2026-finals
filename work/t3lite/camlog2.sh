#!/usr/bin/env zsh
# ★ 11/17 夜 測定: 全重ね・視点だけの最初の画で、作り直した視点の網(cam_net3)が返す視点を本当の視点(json の cond)と突き合わせる。12 step で打ち切り。印 CAMLOG2_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; K=work/t3sub_kl; O=$PWD/$ST/fxh
until ( set -o noclobber; echo "camlog2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
C="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951 --max-steps 12"
run() { P=(); for k in 0 1; do rm -f $O/cl_$1_$k.txt; XENV="T3_CAMNET=1 T3_CAMLOG=$O/cl_$1_$k.txt" VIS_ONLY="$3" EXTRA="$C" $ST/e2eqx.sh cl_$1_$k $K work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($2+k)) > $ST/fxh/cl_$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: 行数 $(cat $O/cl_$1_?.txt | wc -l)"; sleep 10; }
run 3 8871 ""; run v 8873 view
echo "$(date +%H:%M) CAMLOG2_DONE"
