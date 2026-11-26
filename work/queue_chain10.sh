#!/bin/zsh
# chain10(2026-09-08): 「T3 の律速は時間切れ → 速いデモ(mag-scale 2.0)だけで学習」の検証。
#   chain6(手続き 2,384 本、中央 230〜281 step、公式 36/100)と同じ 8,000 step k=8 で、データだけ速いものに置換。
#   既定 SET=m20: Mac pool_t3_fast_m20 + Pod pool_t3_fast_rp/*_m20 = soup 886 / red mug 386 / book 843 / two mugs 531 = 2,646 本
#   SET=all  : m15 も足す(+soup 865 / red mug 439 / book 856 = 4,806 本、速度 2 段階)。two mugs の m15 は 0 本
setopt nullglob
cd ~/dev/PARC2026_pre
SET=${SET:-m20}
rm -rf work/pool_official10; mkdir -p work/pool_official10/rev
SCALES=m20; [ "$SET" = all ] && SCALES="m20 m15"
for s in ${=SCALES}; do
  for f in work/pool_t3_fast_$s/*.npz; do ln "$f" "work/pool_official10/rev/mac_${s}__$(basename $f)"; done
  for d in work/pool_rp/pool_t3_fast_rp/*_$s; do for f in $d/*.npz; do ln "$f" "work/pool_official10/rev/rp_$(basename $d)__$(basename $f)"; done; done
done
echo "束ね($SET): $(ls work/pool_official10/rev | wc -l) ファイル  開始 $(date '+%m/%d %H:%M')"
FREE=$(df -g / | tail -1 | awk '{print $4}'); echo "Mac 空き ${FREE}GB"
MINFILES=3 GATE_MAX=0.5 TAG=official10 DATA=work/pool_official10 STEPS=8000 TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_official.sh > work/chain10.log 2>&1
echo "=== chain10 終了 $(date '+%m/%d %H:%M') ==="; grep -E "★ 成功|掴めた|使い切り" work/eval_t3official10_official.log
