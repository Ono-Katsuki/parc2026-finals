#!/bin/zsh
# 移行後 Pod(POD_ID)の /workspace が揃うのを待って rp_soup_eval.sh を着火(二重起動はしない)
cd ~/dev/PARC2026_pre
S="ssh -p 17018 -o ConnectTimeout=20 root@POD_IP"
prev=0; same=0
for i in $(seq 1 120); do
  cur=$(eval $S "'du -sBG /workspace 2>/dev/null | cut -f1 | tr -d G'")
  ok=$(eval $S "'ls /workspace/parc/oft_model/config.json /workspace/venv_parc/bin/python /workspace/venv_boot/bin/python /workspace/parc/kit/oft_gpu/soup_from_adapters.py /workspace/parc/state/results/ab_curve.md 2>/dev/null | wc -l'")
  echo "$(date +%H:%M) du=${cur}G files=$ok/5"
  if [ "$ok" = "5" ] && [ "$cur" = "$prev" ]; then same=$((same+1)); else same=0; fi
  [ "$same" -ge 2 ] && break
  prev=$cur; sleep 60
done
echo "MIGRATION_SETTLED du=${cur}G $(date '+%m/%d %H:%M')"
running=$(eval $S "'ps -eo args | grep -c \"[r]p_soup_eval\"'")
if [ "$running" != "0" ]; then echo "既に起動済み"; exit 0; fi
scp -P 17018 oft_gpu/rp_soup_eval.sh root@POD_IP:/workspace/parc/rp_soup_eval.sh
eval $S "'cd /workspace/parc && mkdir -p state/logs && nohup bash rp_soup_eval.sh > state/logs/soup_eval.log 2>&1 & sleep 30; tail -5 /workspace/parc/state/logs/soup_eval.log'"
echo "SOUP_LAUNCHED $(date '+%m/%d %H:%M')"
