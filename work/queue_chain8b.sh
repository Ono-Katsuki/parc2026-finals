#!/bin/zsh
# queue_chain8.sh が空ディレクトリ(soup39)の glob で止まった後の続き(束ねは 108 ファイルで完了済み)
cd ~/dev/PARC2026_pre
echo "束ね: $(ls work/pool_official8/rev | wc -l) ファイル"
FREE=$(df -g / | tail -1 | awk '{print $4}'); echo "Mac 空き ${FREE}GB  開始 $(date '+%m/%d %H:%M')"
MINFILES=3 GATE_MAX=0.5 TAG=official8 DATA=work/pool_official8 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain8.log 2>&1
echo "=== chain8 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた" work/eval_t3official8_official.log
