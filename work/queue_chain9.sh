#!/bin/zsh
# chain9(2026-09-07): 「復帰を教えるデータが効く」仮説の T3 検証。
#   手続き j03b/v1a/v1b(2,384 本、chain6 相当) + 復帰入り採取 r1〜r5(2,186 本、RIS 方式の関節角乱し + 途中の押し) = 4,570 本。
#   同種増量の soup s1〜s3(1,615 本)は入れない(chain7→8 で増量は効かなかった)。8,000 step k=8(chain6/7/8 と同じ)
setopt nullglob
cd ~/dev/PARC2026_pre
rm -rf work/pool_official9; mkdir -p work/pool_official9/rev
for d in j03b v1a v1b; do for f in work/pool_t3_official_$d/*.npz; do ln "$f" "work/pool_official9/rev/${d}__$(basename $f)"; done; done
for d in soup_r1 soup_r2 other_r3 other_r4 other_r5; do for f in work/pool_t3_kick_$d/*.npz; do ln "$f" "work/pool_official9/rev/kick_${d}__$(basename $f)"; done; done
echo "束ね: $(ls work/pool_official9/rev | wc -l) ファイル  開始 $(date '+%m/%d %H:%M')"
FREE=$(df -g / | tail -1 | awk '{print $4}'); echo "Mac 空き ${FREE}GB"
MINFILES=3 GATE_MAX=0.5 TAG=official9 DATA=work/pool_official9 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain9.log 2>&1
echo "=== chain9 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた|使い切り" work/eval_t3official9_official.log
