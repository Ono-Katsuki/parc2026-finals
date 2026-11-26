#!/bin/zsh
# T3 スープ評価の完了 + Runpod 自己合成プール(rp2)の rsync 完了を待って chain8:
#   手続き 4,489 本(pool_official7/rev) + 自己合成(Mac pool_t3_self/pool_t3_self_soup、Runpod pool_t3_self_rp、pool_t3_self_rp2) で 8,000 step(fast, k=8)。
cd ~/dev/PARC2026_pre
while pgrep -f "eval_only_t3.sh|eval_t3_policy.py|policy_server.py|rsync.*pool_t3_self_rp2" > /dev/null; do sleep 60; done
echo "=== soup 評価と rp2 転送の完了を確認 $(date '+%m/%d %H:%M') ==="
grep -E "★ 成功" work/eval_t3soup67_official.log
# 場所: soup の checkpoint(9.35GB)は partial.pt から再構築できるので消す
rm -rf work/sft_t3_soup67/checkpoint
echo "$(date '+%Y-%m-%d %H:%M') rm -rf work/sft_t3_soup67/checkpoint (9.35GB, sha256 2ff5f016…, partial.pt 保持。chain8 の領域確保)" >> ~/deletion_ledger.txt
rm -rf work/pool_official8; mkdir -p work/pool_official8/rev
for f in work/pool_official7/rev/*.npz; do ln "$f" "work/pool_official8/rev/$(basename $f)"; done
for f in work/pool_t3_self/*.npz work/pool_t3_self_soup/*.npz; do [ -e "$f" ] && ln "$f" "work/pool_official8/rev/macself__$(basename $f)"; done
for d in work/pool_rp/pool_t3_self_rp/* work/pool_rp/pool_t3_self_rp2/*; do [ -d "$d" ] || continue; for f in "$d"/*.npz; do [ -e "$f" ] && ln "$f" "work/pool_official8/rev/rp_$(basename $d)__$(basename $f)"; done; done
echo "束ね: $(ls work/pool_official8/rev | wc -l) ファイル"
FREE=$(df -g / | tail -1 | awk '{print $4}'); echo "Mac 空き ${FREE}GB"
MINFILES=3 GATE_MAX=0.5 TAG=official8 DATA=work/pool_official8 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain8.log 2>&1
echo "=== chain8 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた" work/eval_t3official8_official.log
