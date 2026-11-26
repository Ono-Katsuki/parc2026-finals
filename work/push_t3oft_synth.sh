#!/bin/zsh
# data_t3oft を scp で送る(macOS の rsync 2.6.9 は protocol error 12 で落ちる)。1 ファイルずつ、失敗は再試行
cd ~/dev/PARC2026_pre
H=root@POD_IP; PT=10321
for f in work/data_t3oft_synth/*.npz work/data_t3oft_synth/task_meta.json work/data_t3oft_synth/SELECT.json work/data_t3oft_synth/SELECT.md; do
  b=$(basename $f); sz=$(stat -f%z $f)
  rsz=$(ssh -p $PT -o ConnectTimeout=20 $H "stat -c%s /workspace/w2/pools/data_t3oft_synth/$b 2>/dev/null || echo 0")
  [ "$sz" = "$rsz" ] && { echo "skip $b"; continue }
  for i in 1 2 3 4 5; do
    scp -P $PT -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=6 $f $H:/workspace/w2/pools/data_t3oft_synth/ && { echo "OK $b $(date '+%H:%M')"; break }
    echo "retry $b $i"; sleep 15
  done
done
n=$(ssh -p $PT -o ConnectTimeout=20 $H 'ls /workspace/w2/pools/data_t3oft_synth/*.npz 2>/dev/null | wc -l')
echo "PUSH_T3OFT_DONE npz=$n $(date '+%m/%d %H:%M')"
