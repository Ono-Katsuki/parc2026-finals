#!/bin/bash
# ★ 10/08 box の最後の枠(約 4h44m)。ユーザーの指示。
#   学習レーン: r2t3f = T3 のラストラン(R1 から、lr 1e-4・batch 4×16・4.5k ごとに保存 → HF_MODELS_USER adapters/r2t3f_s0/ckpt_N)。
#     配合は r2_legs.sh の r2t3f(T3 の手本 75%・同じ場面の順方向の人手再生 25%)。stride は R2T3F_PLAN=100k step で決めるので、
#     box で途中まで回し、伸びが見えたら Runpod で同じ配合のまま続けられる。T3 の判定は Mac の厳しい cond(cond3)で ckpt ごとに。
#   評価レーン(学習と並行、キューだけ): T2 の確定。r2t1sel 18k(Runpod、HF_MODELS_USER adapters/r2t1sel_s0/ckpt_18000 に写し済み)の t2colB → t2、
#     同じ box の R1 の t2 → t2colB(対応比較の相手。機械が違うと 1 本ごとの結果は一致しない)。
#   box の端末で: /work を NVMe にし、kit・r2_prep_data.sh を済ませてから
#     cp /work/kit/oft_gpu/launch_r2t3f.sh /work/ && bash /work/launch_r2t3f.sh
#   トークンはファイルから環境へ(値は出さない)。
export HF_TOKEN=$(cat ~/hf_token_main.txt) HF_PAYLOAD=katsukiono/parc2026-box
# ★ 10/08 夜: HF_MODELS_USER/parc2026-models は 99.9/100GB で満杯 → 途中 ckpt・アダプタ・結果の退避先(HF_MODELS)を katsukiono に切り替える
#   (r2t3f の ckpt は katsukiono adapters/r2t3f_s0/ckpt_N。評価キューの ckpt:r2t1sel:18000 も katsukiono adapters/r2t1sel_s0 に写し済み)
export HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=$HF_TOKEN
for f in /work/kit/work/evalcfg/r2t3f_fwd_files.txt /work/kit/work/evalcfg/r2t3f_exclude.txt /work/kit/work/evalcfg/t2colB_tasks.txt; do
  [ -s "$f" ] || { echo "★ kit に $f が無い(kit の版違い)→ 起動しない"; exit 1; }
done
grep -q "r2t3f" /work/kit/oft_gpu/r2_legs.sh && grep -q "r2t1sel)" /work/kit/oft_gpu/box_chain.sh || { echo "★ kit の r2_legs.sh / box_chain.sh が古い → 起動しない"; exit 1; }
[ -s ~/data/parc/.hf_token_data2 ] || { echo "★ ~/data/parc/.hf_token_data2 が無い(T3 の手本は HF_DATA2_USER)→ 起動しない"; exit 1; }
echo "順方向の一覧 $(wc -l < /work/kit/work/evalcfg/r2t3f_fwd_files.txt) 本・除外 $(wc -l < /work/kit/work/evalcfg/r2t3f_exclude.txt) 本・t2colB $(wc -l < /work/kit/work/evalcfg/t2colB_tasks.txt) タスク"
Q=~/data/parc/eval_queue.txt; mkdir -p ~/data/parc
for l in "r2t1sel18k_t2colB ckpt:r2t1sel:18000 t2colB_tasks.txt 70" "r2t1sel18k_t2 ckpt:r2t1sel:18000 t2_tasks.txt 40" \
         "r1_t2_1008 r1 t2_tasks.txt 40" "r1_t2colB_1008 r1 t2colB_tasks.txt 70"; do
  grep -qxF "$l" "$Q" 2>/dev/null || echo "$l" >> "$Q"
done
echo "== 評価キュー($Q、上から順に測る)=="; cat "$Q"; [ -s "$Q.failed" ] && { echo "== 前回測れなかった行($Q.failed)=="; cat "$Q.failed"; }
setsid nohup bash -c 'flock /work/.push.lock parc-home-sync data-push' >> ~/push_first.log 2>&1 < /dev/null &
COMMON="R2T3F_STEPS=${R2T3F_STEPS:-18000} R2T3F_SAVE=4500 R2T3F_LR=1e-4 R2T3F_PLAN=100000"
# 評価レーンは 10/07 と同じ形(LEGS に学習中のレッグ): 学習の完成を待つ間にキューを流す(box_chain の 1194 行の経路、box で実績あり)。
#   LEGS を空にする形は box で試していないので使わない。学習が終われば r2t3f の t2/t1r も測るが、枠の終わりで止まってよい(T3 の判定は Mac の cond3)
setsid nohup bash -c "until [ -d /work/data_r2t3f ]; do sleep 60; done; cd /work && LANE=eval LEGS=\"r2t3f\" R2_TIER1_SKIP=\"r2t3f\" R2_L90B_SKIP=\"r2t3f\" $COMMON RUN_AB=0 RUN_B_RULER=0 EVAL_PAR=2 EVAL_PAR_IDLE=4 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain_eval.log 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=train LEGS=\"r2t3f\" R2_TIER1_SKIP=\"r2t3f\" $COMMON PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain.log 2>&1 < /dev/null &
sleep 20; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *box_chain.sh*|*data-push*) echo "${p#/proc/} ${a:0:150}";; esac; done
