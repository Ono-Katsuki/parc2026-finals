#!/bin/bash
# ★ 10/28 R3: π₀.₅ の T1/T2 2 レーン(oft_gpu/r3_pi.sh)を box で起こす。設計は records/2026-10-28/r3_design.md。
#   box の端末で: /work を NVMe にし、kit・LIBERO-plus・assets 263(セル 1)を済ませてから
#     cp /work/kit/oft_gpu/launch_r3pi.sh /work/ && bash /work/launch_r3pi.sh
#   ★ GPU は 1 枚: π 学習(約 54GB)+評価 3 組で埋まる。OFT の T3 レッグ(launch_r3t3.sh)とは同じセッションで重ねない。
#   トークンはファイルから(値は出さない)。
P=$HOME/data/parc
grep -q R3_CAP_MIN /work/kit/oft_gpu/r3_pi.sh && grep -q 'startswith("h3_")' /work/kit/oft_gpu/make_mix.py \
  || { echo "★ kit の r3_pi.sh / make_mix.py が古い(セル 1 で kit を取り直す)→ 起動しない"; exit 1; }
for t in .hf_token .hf_token_data .hf_token_data2 .hf_token_models; do
  [ -s "$P/$t" ] || { echo "★ $P/$t が無い → 起動しない"; exit 1; }
done
n=$(ls /work/LIBERO-plus/libero/libero/assets/scenes 2>/dev/null | wc -l)
[ "$n" -ge 263 ] || { echo "★ assets のシーンが $n(263 必要)→ bash ~/assets_fix2.sh"; exit 1; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*|*box_chain.sh*) echo "★ 既に動いている: ${p#/proc/} ${a:0:120} → 重ねない"; exit 1;; esac; done
TAG=${TAG:-r3pa}
END=${R3_END_BY:-$(( $(date +%s) + 11 * 3600 + 1200 ))}   # 起動から 11h20m で学習に再開点を書かせる(12h で box が止まる)。★ 10/31 R3 は 1 セッション 24h → 呼ぶ側が R3_END_BY(epoch 秒)を渡せる
echo "TAG=$TAG R3_END_BY=$(date -d @$END '+%m/%d %H:%M') 設定: ${R3_STEPS:-60000} step・ckpt 毎 ${R3_CKPT_EVERY:-4000}・batch ${R3_BATCH:-8}・lr ${R3_LR:-2.5e-5}"
setsid nohup bash -c "cd /work && LANE=train TAG=$TAG R3_END_BY=$END bash /work/kit/oft_gpu/r3_pi.sh" >> $P/r3_train.log 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=eval TAG=$TAG R3_EVAL_UNTIL=$END bash /work/kit/oft_gpu/r3_pi.sh" >> $P/r3_eval.log 2>&1 < /dev/null &
sleep 20; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*) echo "${p#/proc/} ${a:0:150}";; esac; done
echo "進み具合: tail -f $P/r3_train.log $P/r3_eval.log"
echo "★ 評価中はノートブックで heartbeat セル(1h 無操作で止まる)"
