#!/bin/bash
# ★ 10/07 ラストラン(ユーザーの指示): 学習レーン r2tsel2 → r2tmargin(各 R1 から 9k、4.5k ごとに保存、
#   lr 5e-5・batch 4×16・先生 stride 2 = r2tsel と同じ。LR は定数なので r2tsel の ckpt_9000 と同じ長さで対になる)。
#   最終の物差しは t2 と t2colB(R2_FINAL_RULERS。t2colB = t2col と同じ 9 基タスクの未使用 id 70 本。t2col は隙間の狭い基タスクの特定に使ったので判定に使わない)。
#   評価キューに先に: R1 の t2colB(同じ box の基準)、r2tsel 18k と 9k の t2colB(r2tsel を同じ物差しで)。T1 は R1 のまま(T2 だけの提出候補)。
#   box の端末で: /work を NVMe にし、kit・r2_prep_data.sh を済ませてから
#     cp /work/kit/oft_gpu/launch_r2last.sh /work/ && bash /work/launch_r2last.sh
#   トークンはファイルから環境へ(値は出さない)。
export HF_TOKEN=$(cat ~/hf_token_main.txt) HF_PAYLOAD=katsukiono/parc2026-box
LEGS_="r2tsel2 r2tmargin"
for f in /work/kit/work/evalcfg/r2tsel2_files.txt /work/kit/work/evalcfg/t2colB_tasks.txt; do [ -s "$f" ] || { echo "★ kit に $f が無い(kit の版違い)→ 起動しない"; exit 1; }; done
[ -d /work/kit/work/pool_teacher_margin ] || { echo "★ kit に work/pool_teacher_margin が無い → 起動しない"; exit 1; }
echo "r2tsel2 の一覧 $(wc -l < /work/kit/work/evalcfg/r2tsel2_files.txt) 本・余裕の先生 $(ls /work/kit/work/pool_teacher_margin | wc -l) 本・t2colB $(wc -l < /work/kit/work/evalcfg/t2colB_tasks.txt) タスク"
Q=~/data/parc/eval_queue.txt; mkdir -p ~/data/parc
for l in "r1sub_t2colB r1 t2colB_tasks.txt 70" "r2tsel18k_t2colB ckpt:r2tsel:18000 t2colB_tasks.txt 70" "r2tsel9k_t2colB ckpt:r2tsel:9000 t2colB_tasks.txt 70"; do
  grep -qxF "$l" "$Q" 2>/dev/null || echo "$l" >> "$Q"
done
echo "== 評価キュー($Q、上から順に測る)=="; cat "$Q"; [ -s "$Q.failed" ] && { echo "== 前回測れなかった行($Q.failed)=="; cat "$Q.failed"; }
setsid nohup bash -c 'flock /work/.push.lock parc-home-sync data-push' >> ~/push_first.log 2>&1 < /dev/null &
COMMON="LEGS=\"$LEGS_\" R2_TIER1_SKIP=\"$LEGS_\" R2_FINAL_RULERS=\"t2 t2colB\" R2T_TSTRIDE=2 R2T_STEPS=9000 R2T_SAVE=4500 R2T_LR=5e-5"
setsid nohup bash -c "until [ -d /work/data_r2tsel2 ]; do sleep 60; done; cd /work && LANE=eval $COMMON RUN_AB=0 EVAL_PAR=2 EVAL_PAR_IDLE=4 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain_eval.log 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=train $COMMON PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain.log 2>&1 < /dev/null &
sleep 20; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *box_chain.sh*|*data-push*) echo "${p#/proc/} ${a:0:150}";; esac; done
