#!/bin/bash
# ★ 10/30 夜 手本の後からの平滑化を σ 2.5 → 1.5 → 1.0 の段々で(r3_smooth.py + r3_transplant.sh)。滑らかにした成功は r3gen/ppds<k>_i0。
#   どの σ でも再生に失敗した課題は元の手本のまま。setsid nohup bash ~/r3x/r3_smooth_chain.sh <元の置き場...> >> ~/r3x/smooth_chain.log 2>&1 &
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
SRC="$*"; k=0; prev="ppds1_i0"   # ★ 出力の置き場は <名前>_i0(10/30 は _i0 を付け忘れて飛ばしが効かず、σ 1.5・1.0 で 819 本を全部やり直した)
for sg in 2.5 1.5 1.0; do
  k=$((k + 1)); nm=ppds$((k + 1))
  echo "$(date '+%m/%d %H:%M') σ=$sg → $nm(元 $SRC、済み $prev)"
  $PY ~/r3x/r3_smooth.py $P $nm --src $SRC --sigma $sg --skip-dirs $prev | tail -1
  [ "$(grep -c . $P/$nm.txt)" -gt 0 ] && nice -n 10 bash ~/r3x/r3_transplant.sh $nm 2 | tail -2
  prev="$prev ${nm}_i0"
done
echo "$(date '+%m/%d %H:%M') SMOOTH_CHAIN_DONE"
