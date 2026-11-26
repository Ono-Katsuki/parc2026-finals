#!/bin/bash
# ★ 11/20 11:40 Pod(Linux・NVIDIA EGL・Qwen bf16 = 採点側に近い描画)で s6 + kind6 + ft23b の通し。Mac(GL・float16)の同じ条件と比べる。印 PR_DONE
#   pod_offcl = 公式 4 課題 × 10・摂動なし(Mac: qft23b_offcl)/ pod_c951 = cs60 全重ね 種 951(Mac: qft23b_c951 32/60・t=0 は完全に対)/ pod_off951 = 公式 4 課題 × 10・全重ね(Mac: qft23b_off951)
W=/root/sim/pre/work; F=/root/sim/PARC2026_final/compe/t3/assets/init_files/libero_t3; M="--meta $W/t3_train/BENCH.json"
two() { n=$1; bd=$2; id=$3; ep=$4; pt=$5; shift 5
  for k in 0 1; do bash /root/sim/podrun.sh ${n}_$k ${bd}_$k $id $ep $((pt+k)) "$@" > /root/sim/out/${n}_$k.out 2>&1 < /dev/null & done; wait
  echo "$(date +%H:%M) $n: $(grep -ah '合計' /root/sim/out/${n}_?.out | tr '\n' ' ')"; }
mkdir -p /root/sim/out
two pod_offcl $W/t3sub/offb $F 10 9201
two pod_c951 $W/t3sub/cs $W/t3_gtr_init_h 2 9203 $M --cond-hard --cond-seed 951
two pod_off951 $W/t3sub/offb $F 10 9205 $M --cond-hard --cond-seed 951
echo PR_DONE
