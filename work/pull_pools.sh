#!/bin/zsh
# Pod の復帰データ(pool_kick_* 6 カテゴリ、pool_t3_kick_rp)を Mac work/pool_rp/ に回収
cd ~/dev/PARC2026_pre
export RSYNC_RSH="ssh -p 14238 -o ConnectTimeout=20"
for d in pool_kick_ris pool_kick_objects pool_kick_noise pool_kick_camera pool_kick_background pool_kick_light pool_t3_kick_rp; do
  rsync -a --partial root@POD_IP:/workspace/parc/pools/$d work/pool_rp/ && echo "OK $d $(date '+%m/%d %H:%M')" || echo "FAIL $d"
done
echo "PULL_POOLS_DONE $(date '+%m/%d %H:%M')"
