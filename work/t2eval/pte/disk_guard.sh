#!/bin/zsh
# ★ 11/10 ディスク番: 空きが 2GB を切ったら π の取り出し・確認チェーン・サーバを止める(スワップで急に減る。枯渇は黙って壊れる)
while sleep 20; do
  f=$(df -k ~ | tail -1 | awk '{print int($4/1048576*10)}')
  if [ $f -lt 20 ]; then echo "$(date '+%H:%M') ★ ディスク空き $((f/10)).$((f%10))GB → 止める"; pkill -f hf_zip_policy.py; pkill -f "pte/spd[0-9]?.sh"; pkill -f mac_memg.sh; pkill -f "policy_server.py --port 8475"; pkill -f collect_dpo.py; exit 1; fi
  pgrep -f "pte/spd[0-9]?.sh|hf_zip_policy|hf_get.py" > /dev/null || { echo "$(date '+%H:%M') ディスク番 終了 空き $((f/10)).$((f%10))GB"; exit 0; }
done
