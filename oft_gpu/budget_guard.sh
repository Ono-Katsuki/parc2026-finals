#!/bin/bash
# ★ 11/02 R3 の最後のセッション用の見張り。コース全体の持ち時間(起動時点で残り 21h19m)が 21:06 UTC ごろに尽き、
#   セッションの期限(23:47)より先に止まる → deadline_guard(期限の 8 分前)は間に合わない。尽きると起動も取り出しもできない。
#   20:00 と 20:20 UTC に ~/data を data-push(錠 /work/.push.lock で他の push と直列)。Stop My Server は Claude が hub/home で押す(20:30 まで)。
#   usage: setsid nohup bash ~/r3x/budget_guard.sh 20:00 20:20 >> ~/data/parc/budget_guard.log 2>&1 < /dev/null &
say() { echo "$(date -u '+%m/%d %H:%M:%S') budget_guard: $*"; }
TIMES=("$@"); [ ${#TIMES[@]} -gt 0 ] || TIMES=(20:00 20:20)
for T in "${TIMES[@]}"; do
  now=$(date -u +%s); tgt=$(date -u -d "today $T" +%s)
  say "待機: $T UTC まで $(( (tgt - now) / 60 )) 分"
  [ "$tgt" -gt "$now" ] && sleep $(( tgt - now ))
  t0=$(date +%s)
  ( flock -w 600 9 || { say "★ 錠が取れず push を飛ばした"; exit 0; }
    parc-home-sync data-push > /dev/null 2>&1 && say "data-push した($(( $(date +%s) - t0 )) 秒)" || say "★ data-push 失敗" ) 9>/work/.push.lock
done
say "BUDGET_GUARD_DONE"
