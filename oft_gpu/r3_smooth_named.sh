#!/bin/bash
# ★ 10/31 r3_smooth_chain.sh の名前を選べる版(chain は出力名が ppds2〜4 に固定で、新しい元に使うと既存の置き場と重なる)。記録 records/2026-10-30/r3x.md。
#   usage: r3_smooth_named.sh <元の置き場(r3gen の下)> <最初の番号 k> [並列 1]   → σ 2.5 / 1.5 / 1.0 を ppds<k> / ppds<k+1> / ppds<k+2> へ
#   例: r3_smooth_named.sh ppdl_i0 5   (LR5/LR6 の最短路の手本 → ppds5〜7)
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
SRC=$1; K=$2; NP=${3:-1}; prev=""
for sg in 2.5 1.5 1.0; do
  nm=ppds$K; K=$((K + 1))
  echo "$(date '+%m/%d %H:%M') σ=$sg → $nm(元 $SRC、済み $prev)"
  $PY ~/r3x/r3_smooth.py $P $nm --src $SRC --sigma $sg ${prev:+--skip-dirs $prev} | tail -1
  [ "$(grep -c . $P/$nm.txt)" -gt 0 ] && nice -n 10 bash ~/r3x/r3_transplant.sh $nm $NP | tail -2
  prev="$prev ${nm}_i0"
done
echo "$(date '+%m/%d %H:%M') SMOOTH_NAMED_DONE $SRC"
