#!/bin/bash
# ★ 10/06 予定の box: 学習レーン r2tsft(先生 SFT、R1 から 18k、3k ごとに保存)→ r2dpo(DPO、R1 から 9k、1.5k ごとに保存)。
#   評価レーンは 3,000 step ごとに t2・t1r、最終は l90b も。zip・公式 tier1 は作らない(R2_TIER1_SKIP、S3 がほぼ満杯)。
#   box の端末で: /work を NVMe にし、chain_r2.ipynb のセル 1(kit)・セル 2(r2_prep_data.sh)を済ませてから
#     cp /work/kit/oft_gpu/launch_r2tsft_dpo.sh /work/ && bash /work/launch_r2tsft_dpo.sh
#   トークンはファイルから環境へ(値は出さない)。
export HF_TOKEN=$(cat ~/hf_token_main.txt) HF_PAYLOAD=katsukiono/parc2026-box
LEGS_="r2tsft r2dpo"
# ★ 10/05 いつもの評価(ユーザーの指示): 同じ box の R1(model_r1base = 2 本の出発点)を基準として先に測る。
#   評価キューは途中 ckpt より先に 1 行ずつ処理される。名前は 10/02 の言葉の基準と同じ r1sub_*。印が既にあれば box_chain が飛ばす。
#   box の評価は 1 本約 8 秒(t2 160 本で 12〜20 分)なので、いつもの物差し t2・t1r・l90b を全部(合計 1h 前後)
Q=~/data/parc/eval_queue.txt; mkdir -p ~/data/parc
for l in "r1sub_t2 r1 t2_tasks.txt 40" "r1sub_t1r r1 t1_ruler_tasks.txt 90" "r1sub_l90b r1 l90b_tasks.txt 112"; do grep -qxF "$l" "$Q" 2>/dev/null || echo "$l" >> "$Q"; done
echo "== 評価キュー($Q、上から順に測る)=="; cat "$Q"; [ -s "$Q.failed" ] && { echo "== 前回測れなかった行($Q.failed)=="; cat "$Q.failed"; }
setsid nohup bash -c 'flock /work/.push.lock parc-home-sync data-push' >> ~/push_first.log 2>&1 < /dev/null &
setsid nohup bash -c "until [ -d /work/data_r2tsft ]; do sleep 60; done; cd /work && LANE=eval LEGS=\"$LEGS_\" RUN_AB=0 R2_TIER1_SKIP=\"$LEGS_\" CKPT_EVAL_EVERY=3000 CKPT_EVAL_EVERY_TRAINING=3000 EVAL_PAR=2 EVAL_PAR_IDLE=4 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain_eval.log 2>&1 < /dev/null &
# ★ 10/06 r2tsft の先生の間隔(ユーザーの指示): 作り直し後の先生の手本は約 4,200 本・約 70 万フレーム。2 フレームおきだと学習の約 65% を占める
#   → 4 フレームおきで約 5 割(文献の標準: Sirius は介入比 0.5 で最大、IWR・IntervenGen は 1:1)。先生は毎 step 閉ループなのでどのフレームも正しい組で、場面の種類は減らない
# ★ 10/06 遅い成功を外す(ユーザーの指示): R1 自身の成功例・元データの 250 step 超(own で 496/8,594 本)を読み込みで外す(oft/convert_data の PARC_MAX_STEPS)。
#   ★ 一律 250 は長いタスク(電子レンジのマグは R1 の成功の 90% が 250 超)を消すので、上限は「同じ基タスクの成功の中央値 × 1.5(最低 250)」(PARC_MAX_STEPS_REL=1.5)。
#   先生の手本は build_teacher_sft で、基タスクごとの |z|(人手デモの 99% 点、最低 5)と長さ(R1 の中央値 × 1.5、最低 250)を外し済み
# ★ 10/05 r2dpo を本気に(ユーザーの指示): 負け側 = R1 の出力の DPO はロジット ≈ 2β ×(先生へ動いた距離)で、
#   β 20 だと 1 要素平均 0.075 動いた所で飽和 = 先生と R1 の差(試走 0.19)の 4 割で止まる。β 8 で飽和点 ≈ 0.19(先生まで寄れる、先生を越えては押さない)。
#   最初の勾配は β × 重みに比例 → 重み 0.3 → 0.75 で最初の押しは β 20・重み 0.3 と同じ(Codex の懸念の範囲は超えない)。lr 5e-5・R1 自身の成功例の錨はそのまま
setsid nohup bash -c "cd /work && LANE=train LEGS=\"$LEGS_\" R2_TIER1_SKIP=\"$LEGS_\" R2_DPO_B=6 R2_DPO_W=1.0 R2T_TSTRIDE=4 PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain.log 2>&1 < /dev/null &
sleep 20; pgrep -af "box_chain|data-push" | cut -c1-160
