#!/bin/bash
# ★ 10/20 R3 の T3 学習 r3t3(ユーザーの指示10/20: 出発点は R2 の T3 最終・新しい手本の群を 2〜3 割・HF へ上げる)。
#   学習レーンだけ。T3 の判定は Mac(work/eval_r3t3_mac.sh: u40 = 手本 0 本の 30 課題と手本ありの 10 課題・cond3、4.5k ごとの ckpt)。
#   出発点 = R1 → r2t3f 63k → r2t3ft 9k の 2 段焼き(box_chain の t3r2base_prepare が katsukiono のアダプタから焼く)の上に新しい LoRA、lr 5e-5。
#   配合 = r2_legs.sh の r3t3(t3new 251 本 × 2 ≈ 34%・R2 の T3 の 4 群 + s3。R3T3_PLAN=72k で決めるので 36k で止めても同じ配合で続けられる)。
#   途中 ckpt は 4.5k ごとに HF_MODELS_USER/parc2026-models の adapters/r3t3_s0/ckpt_N へ(katsukiono は 74/100GB)。最終はルートの adapters/r3t3_s0。
#   box の端末で: /work を NVMe にし、kit(セル 1)・r2_prep_data.sh(順方向の人手再生 pool_l90_replay が要る)を済ませてから
#     cp /work/kit/oft_gpu/launch_r3t3.sh /work/ && bash /work/launch_r3t3.sh
#   トークンはファイルから環境へ(値は出さない)。
# ★ 10/30 既定のレッグを r3t3g(r3t3 + 10/28〜29 の格子の手本 8 プール 1,538 本を t3new へ、t3new 45%)に。R3T3_LEG=r3t3 で従来どおり。
#   r3t3g は R3T3_PLAN 72k の配合を 72k まで回す(24h のセッションに収まる、約 11h)
LEG=${R3T3_LEG:-r3t3g}
[ -s ~/hf_token_main.txt ] || { echo "★ ~/hf_token_main.txt が無い(出発点のアダプタは katsukiono)→ 起動しない"; exit 1; }
export HF_TOKEN=$(cat ~/hf_token_main.txt) HF_PAYLOAD=katsukiono/parc2026-box
export HF_MODELS=HF_MODELS_USER/parc2026-models
unset HF_MODELS_TOKEN   # box_chain の hf_models_token が ~/data/parc/.hf_token_models を読む(HF_MODELS_USER 用)
for f in /work/kit/work/evalcfg/r2t3f_fwd_files.txt /work/kit/work/evalcfg/r2t3f_exclude.txt /work/kit/work/evalcfg/r3_instr_fix.json; do
  [ -s "$f" ] || { echo "★ kit に $f が無い(kit の版違い)→ 起動しない"; exit 1; }
done
grep -q 'if \[ "$leg" = r3t3 \]' /work/kit/oft_gpu/r2_legs.sh && grep -q "^t3r2base_prepare()" /work/kit/oft_gpu/box_chain.sh \
  && { [ "$LEG" != r3t3g ] || grep -q 'r3t3|r3t3g' /work/kit/oft_gpu/box_chain.sh; } \
  && grep -q PARC_INSTR_FIX /work/kit/work/dpo_data_loader.py || { echo "★ kit の r2_legs.sh / box_chain.sh / dpo_data_loader.py が古い → 起動しない"; exit 1; }
[ -s ~/data/parc/.hf_token_data2 ] || { echo "★ ~/data/parc/.hf_token_data2 が無い(T3 の手本は HF_DATA2_USER)→ 起動しない"; exit 1; }
[ -s ~/data/parc/.hf_token_models ] || { echo "★ ~/data/parc/.hf_token_models が無い(途中 ckpt の退避先 HF_MODELS_USER)→ 起動しない"; exit 1; }
echo "順方向の一覧 $(wc -l < /work/kit/work/evalcfg/r2t3f_fwd_files.txt) 本・除外 $(wc -l < /work/kit/work/evalcfg/r2t3f_exclude.txt) 本・指示文の差し替え $(grep -c '": "' /work/kit/work/evalcfg/r3_instr_fix.json) 通り"
setsid nohup bash -c 'flock /work/.push.lock parc-home-sync data-push' >> ~/push_first.log 2>&1 < /dev/null &
ST_DEF=36000; [ "$LEG" = r3t3g ] && ST_DEF=72000
COMMON="R3T3_STEPS=${R3T3_STEPS:-$ST_DEF} R3T3_SAVE=${R3T3_SAVE:-4500} R3T3_LR=${R3T3_LR:-5e-5} R3T3_PLAN=${R3T3_PLAN:-72000} ${R3T3_NEW_FRAC:+R3T3_NEW_FRAC=$R3T3_NEW_FRAC}"   # t3new の割合はレッグの既定(r3t3 0.3・r3t3g 0.45)
echo "レッグ $LEG 設定: $COMMON PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5"
setsid nohup bash -c "cd /work && LANE=train LEGS=\"$LEG\" $COMMON PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 bash /work/kit/oft_gpu/box_chain.sh" >> ~/data/parc/chain.log 2>&1 < /dev/null &
sleep 20; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *box_chain.sh*|*data-push*) echo "${p#/proc/} ${a:0:150}";; esac; done
echo "進み具合: tail -f ~/data/parc/chain.log"
