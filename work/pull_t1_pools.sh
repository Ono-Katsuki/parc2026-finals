#!/bin/zsh
# Pod の Track1 プール tar(T1_POOLS_DONE)を待って Mac の upload.nosync に引く。cron が work/pull_t1_pools.log を見る
UP="/Users/USER/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync"
S="ssh -o ConnectTimeout=20 -p 14238 root@POD_IP"
until $S 'test -f /workspace/parc/state/T1_POOLS_DONE' 2>/dev/null; do
  if $S 'grep -q "★" /workspace/parc/state/make_t1_pools2.log && ! pgrep -f make_t1_pools2.sh >/dev/null' 2>/dev/null; then
    echo "T1_POOLS_FAILED $(date '+%m/%d %H:%M')"; $S 'tail -5 /workspace/parc/state/make_t1_pools2.log'; exit 1; fi
  sleep 300
done
$S 'ls -la /workspace/parc/track1_pools.tar.zst'
FREE=$(df -g / | tail -1 | awk '{print $4}'); echo "Mac free ${FREE}GB"
[ "$FREE" -lt 16 ] && { echo "MAC_SPACE_LOW"; exit 1; }
rsync -av --partial -e "ssh -p 14238" root@POD_IP:/workspace/parc/track1_pools.tar.zst "$UP/" && echo "RSYNC_T1_DONE $(date '+%m/%d %H:%M')"
ls -la "$UP/"
