#!/bin/zsh
# chain8 再着火(データ: chain7 − v1d/j03/初回 + 自己合成 ≈ 4,750 本、RAM に収める)
cd ~/dev/PARC2026_pre
echo "束ね: $(ls work/pool_official8/rev | wc -l) ファイル  開始 $(date '+%m/%d %H:%M')"
MINFILES=3 GATE_MAX=0.5 TAG=official8 DATA=work/pool_official8 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain8.log 2>&1
echo "=== chain8 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた" work/eval_t3official8_official.log
