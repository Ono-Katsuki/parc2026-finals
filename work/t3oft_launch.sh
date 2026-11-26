#!/bin/zsh
# 新 Pod でスープ評価(SOUP_EVAL_DONE)を待ち、選定データ(work/data_t3oft)を送って rp_t3_oft.sh を着火する。
#   ディスク: 着火前に model_soupa1(再現可)と runs/{f5x,bal}_s0(HF 退避済み)を消して余裕を作る(台帳記入)。
cd ~/dev/PARC2026_pre
S="ssh -p 17018 -o ConnectTimeout=20 root@POD_IP"
export RSYNC_RSH="ssh -p 17018 -o ConnectTimeout=20"
[ -f work/data_t3oft/task_meta.json ] && [ -f work/data_t3oft/SELECT.json ] || { echo "★ data_t3oft が未完(task_meta/SELECT)"; exit 1; }
for i in $(seq 1 240); do
  st=$(eval $S "'grep -c SOUP_EVAL_DONE /workspace/parc/state/logs/soup_eval.log 2>/dev/null'")
  [ "$st" != "0" ] && [ -n "$st" ] && break
  sleep 120
done
echo "soup done → データ転送 $(date '+%m/%d %H:%M')"
rsync -a --partial work/data_t3oft/ root@POD_IP:/workspace/parc/pools/data_t3oft/ || { echo "★ rsync 失敗"; exit 1; }
scp -P 17018 oft_gpu/rp_t3_oft.sh root@POD_IP:/workspace/parc/rp_t3_oft.sh
eval $S "'cd /workspace/parc; rm -rf model_soupa1 runs/f5x_s0 runs/bal_s0 hf_dl; echo \"\$(date +%Y-%m-%d\\ %H:%M) rm model_soupa1(15GB、soup 焼き込み。アダプタから再現可) runs/f5x_s0 runs/bal_s0(HF runs/ に退避済み) hf_dl(取得の一時) — T3 OFT 学習の空き確保\" >> state/deletion_ledger_pod.txt; du -sBG /workspace | cut -f1; nohup bash rp_t3_oft.sh > state/logs/t3_oft.log 2>&1 & sleep 20; tail -3 state/logs/t3_oft.log'"
echo "T3OFT_LAUNCHED $(date '+%m/%d %H:%M')"
