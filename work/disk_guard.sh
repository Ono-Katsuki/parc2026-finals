#!/bin/zsh
# 空きが23GB(=学習checkpoint約7-10GBの余地)を切ったら公式データDLを一時停止する。
# snapshot_download は再開可能なので、止めても損失は無い。
while pgrep -f "snapshot_download\|lp_download" > /dev/null || ps aux | grep -q "[l]ibero_plus_lerobot"; do
  free=$(df -g / | awk 'NR==2{print $4}')
  if [ "$free" -lt 23 ]; then
    pkill -f "lp_download" 2>/dev/null
    # DL本体(python snapshot)を止める
    for pid in $(ps aux | grep "[s]napshot_download\|[h]uggingface" | awk '{print $2}'); do kill $pid 2>/dev/null; done
    ps aux | grep "python - " | grep -v grep | awk '{print $2}' | while read pid; do
      lsof -p $pid 2>/dev/null | grep -q libero_plus_lerobot && kill $pid
    done
    echo "$(date '+%H:%M') 空き${free}GB<23GB: DLを停止した" >> work/disk_guard.log
    break
  fi
  sleep 120
done
