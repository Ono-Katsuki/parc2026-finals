#!/bin/zsh
# chain8 の holdout 評価完了後: soup678(6+7+8 平均) → 公式評価 → soup78 → 公式評価。checkpoint は評価後に消す(partial.pt から再構築可)
cd ~/dev/PARC2026_pre
while pgrep -f "eval_only_t3.sh|eval_t3_policy.py|policy_server.py" > /dev/null; do sleep 60; done
echo "=== chain8 評価完了を確認 $(date '+%m/%d %H:%M') ==="; grep "成功" work/eval_t3official8_holdout.log | tail -1
rm -rf work/sft_t3_official8/checkpoint
echo "$(date '+%Y-%m-%d %H:%M') rm -rf work/sft_t3_official8/checkpoint (9.8GB, sha256 d892b45b…, partial.pt 保持。soup 用の領域確保)" >> ~/deletion_ledger.txt
for S in "soup678 official6 official7 official8" "soup78 official7 official8"; do
  set -- ${=S}; TAG=$1; shift
  echo "=== $TAG = 平均($*) $(date '+%m/%d %H:%M') ==="
  ./venv/bin/python work/make_soup.py $TAG "$@" || { echo "★ soup 失敗"; continue; }
  ./venv/bin/python work/rebuild_ckpt.py work/sft_t3_$TAG 2>&1 | tail -2
  TAG=$TAG zsh work/eval_only_t3.sh > work/eval_only_t3_$TAG.log 2>&1
  echo "--- $TAG 結果"; grep -E "★ 成功|掴めた|使い切り" work/eval_t3${TAG}_official.log
  rm -rf work/sft_t3_$TAG/checkpoint
  echo "$(date '+%Y-%m-%d %H:%M') rm -rf work/sft_t3_$TAG/checkpoint (評価済み、partial.pt 保持)" >> ~/deletion_ledger.txt
done
echo "=== soup 終了 $(date '+%m/%d %H:%M') ==="
