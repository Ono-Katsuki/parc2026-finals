#!/bin/bash
# ★ 11/20 Pod の見張り: 締め切りのファイル(epoch 秒。書き換えれば延びる)+ 1h を過ぎたら Pod を止める。NO_STOP のファイルがあれば止めない。
#   締め切りのファイルが無い・0 のときは止めない(誤って止める側に倒さない)。
#   usage: setsid bash rt_watchdog.sh <締め切りのファイル> <NO_STOP のファイル> <ログ> &
DL=$1; NOSTOP=$2; LOG=$3
while :; do
  d=$(cat "$DL" 2>/dev/null); d=${d:-0}
  if [ "$d" -gt 0 ] && [ "$(date +%s)" -ge $(( d + 3600 )) ] && [ ! -f "$NOSTOP" ]; then break; fi
  sleep 300
done
id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
echo "$(date -u) 締め切り+1h → stop $id" >> "$LOG"
RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p') runpodctl stop pod "$id" >> "$LOG" 2>&1
