#!/bin/bash
# ★ 11/02 箱の終わり(22:46 UTC)の前に手本作りの先生を止める。deadline_guard の data-push(22:38・22:43)の最中に npz を書きかけないため。
#   止めるのは rim_b.sh・r3_gen_grid_box.sh と、出力が pool_t3g1101_* の teacher_x だけ(cmdline で確かめる。pkill -f は使わない)。学習・評価には触らない。
#   usage: setsid nohup bash ~/r3x/stop_gen_at.sh 22:33 >> ~/data/parc/stop_gen.log 2>&1 < /dev/null &
T=${1:-22:33}
say() { echo "$(date -u '+%m/%d %H:%M:%S') stop_gen: $*"; }
now=$(date -u +%s); tgt=$(date -u -d "today $T" +%s)
say "待機: $T UTC まで $(( (tgt - now) / 60 )) 分"
[ "$tgt" -gt "$now" ] && sleep $(( tgt - now ))
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$c" in *bash*r3x/rim_b.sh*|*bash*r3x/r3_gen_grid_box.sh*) kill "${p#/proc/}" 2>/dev/null && say "止めた ${c:0:40} ${p#/proc/}";; esac
done
sleep 2
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$c" in *teacher_x.py*pool_t3g1101_*) kill "${p#/proc/}" 2>/dev/null && say "止めた先生 ${p#/proc/}";; esac
done
say "STOP_GEN_DONE"
