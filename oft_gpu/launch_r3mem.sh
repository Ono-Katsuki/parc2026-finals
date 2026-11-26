#!/bin/bash
# ★ 10/29 暗記の密度テスト r3mem を box で起こす(r3_pi.sh の 2 レーン、TAG=r3mem)。記録 records/2026-10-29/r3_datagen.md「次の提案」。
#   π を平均化 OFT の T1 手本 200 課題だけで 45k step(batch 8)= 1 課題 1,800 点。ckpt 11,250 / 22,500 / 33,750 / 45,000 が 450 / 900 / 1,350 / 1,800 点。
#   物差しは memE(学習した 200 課題)・memU(学習していない 200 課題)・memF(学習した 100 課題の init 40・41)を π ベースと対で。
#   前提: kit・LIBERO-plus・assets 263・ImageMagick(r3mem_boot.sh の前半)、~/r3mem の上書きを /work/kit に写し済み、
#         ~/data/parc/r3gen/dgte_t1m200(200 本)と ~/data/parc/r3mem_mem{E,U,F}.txt(r3mem_select.py)がある
P=$HOME/data/parc
n=$(ls "$P"/r3gen/dgte_t1m200/*.npz 2>/dev/null | wc -l)
[ "$n" -eq 200 ] || { echo "★ 学習データ r3gen/dgte_t1m200 が $n 本(200 のはず)→ 起動しない"; exit 1; }
for s in memE memU memF; do [ -s "$P/r3mem_$s.txt" ] || { echo "★ 物差し $P/r3mem_$s.txt が無い → 起動しない"; exit 1; }; done
grep -q R3_JERK_DROP /work/kit/oft_gpu/r3_pi.sh && grep -q 'startswith("dgte_")' /work/kit/oft_gpu/make_mix.py \
  || { echo "★ kit の r3_pi.sh / make_mix.py が r3mem 用でない(~/r3mem から写す)→ 起動しない"; exit 1; }
# ★ 10/30 R3MEM_SETS で物差しを差し替える(r3x: memS memN memM = 覚えた成功の頑健さ、memR memA memB = π の後処理、records/2026-10-30/r3x.md)。
#   R3MEM_BASE で π ベースの物差しを別に(空 = 測らない。既定は R3MEM_SETS と同じ)
[ -z "${R3MEM_SETS:-}" ] || grep -q 'mem\[SNMRABGHVW\]' /work/kit/oft_gpu/r3_pi.sh || { echo "★ kit の r3_pi.sh に memS/N/M が無い → 起動しない"; exit 1; }
# ★ 準備の印は ~/data(S3)に残るが /work は起動ごとに空。重みが無いのに印があると評価レーンが待たずに進む
[ -f /work/kit/finals_pi/model_weights/policy/model.safetensors ] || rm -f "$P/stamps/p00_r3_prep"
export TAG=r3mem R3_SOURCES=none R3_GEN_POOLS=dgte_t1m200 R3_CATS='Background Textures,Light Conditions' \
       R3_STEPS=45000 R3_CKPT_EVERY=11250 R3_HF_EVERY=45000 R3_EVAL_SETS="${R3MEM_SETS:-memE memU memF}" R3_BASE_SETS="${R3MEM_BASE-${R3MEM_SETS:-memE memU memF}}" R3_NO_GEN=1 \
       R3_JERK_DROP=0   # ★ make_mix の既定は jerk 上位 25% を落とす → 200 課題のうち 27 が抜けて memE が汚れる(10/29 空試しで判明)
echo "r3mem: 学習 200 課題 × 45k step(1 課題 1,800 点)・物差し memE/memU/memF・練習データなし"
bash /work/kit/oft_gpu/launch_r3pi.sh
