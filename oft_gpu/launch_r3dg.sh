#!/bin/bash
# ★ 10/29 R3: 平均化 OFT のデータ作りレーン(oft_gpu/r3_datagen.sh)を box で起こす。記録 records/2026-10-29/r3_datagen.md
#   box の端末で、/work を NVMe にし kit・LIBERO-plus・assets 263・ImageMagick(r3dg_1029.ipynb のセル 1・2)を済ませてから
#     bash /work/kit/oft_gpu/launch_r3dg.sh
#   ★ GPU は 1 枚: π の学習レーン(launch_r3pi.sh)・OFT の T3 レッグ(launch_r3t3.sh)と同じセッションに重ねない。
#   止める時刻: コンテナの起動(PID 1 の起動時刻)から 11h25m(box は 12h で必ず止まる。最後の push と Stop My Server の分を残す)。DG_END_BY で上書き可
P=$HOME/data/parc
for f in /work/kit/oft_gpu/r3_datagen.sh /work/kit/oft_gpu/dg_te_server.py /work/kit/work/collect_dpo.py; do
  [ -f "$f" ] || { echo "★ $f が無い(セル 2 の上書きを確認)→ 起動しない"; exit 1; }
done
[ -s "$P/.hf_token" ] || { echo "★ $P/.hf_token が無い → 起動しない"; exit 1; }
n=$(ls /work/LIBERO-plus/libero/libero/assets/scenes 2>/dev/null | wc -l)
[ "$n" -ge 263 ] || { echo "★ assets のシーンが $n(263 必要)→ 起動しない"; exit 1; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_datagen.sh*|*r3_pi.sh*|*box_chain.sh*) echo "★ 既に動いている: ${p#/proc/} ${a:0:120} → 重ねない"; exit 1;; esac; done
T0=$(( $(date +%s) - $(ps -o etimes= -p 1 | tr -d ' ') ))
END=${DG_END_BY:-$(( T0 + 11 * 3600 + 1500 ))}
echo "コンテナ起動 $(date -d @$T0 '+%m/%d %H:%M') → 止める $(date -d @$END '+%m/%d %H:%M')(残り $(( (END - $(date +%s)) / 60 )) 分)"
[ $(( END - $(date +%s) )) -gt 1800 ] || { echo "★ 残り 30 分未満 → 起動しない"; exit 1; }
setsid nohup bash -c "cd /work && DG_END_BY=$END bash /work/kit/oft_gpu/r3_datagen.sh" >> $P/r3dg.log 2>&1 < /dev/null &
sleep 15; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_datagen.sh*) echo "${p#/proc/} ${a:0:150}";; esac; done
echo "進み具合: grep '##########' $P/r3dg.log; tail -5 $P/r3dg.log"
echo "★ 生成中はノートブックで見張りセル(1h 無操作で止まる)"
