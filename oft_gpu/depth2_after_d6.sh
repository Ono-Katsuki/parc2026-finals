#!/bin/bash
# ★ 11/01 box の深さ 1 周目(TAG=d6)が終わったら、2 周目(TAG=d8)を始める。記録 records/2026-10-30/r3x.md。
#   depth_next_box.py で「目標 15 本に足りない課題 × 当たり率で決めた init の本数」の表(Mac の PASS=7 の課題は除く)→ r3_gen_grid_box2.sh NFILE=…
#   (init の種 10・NI 40 が上限・8 並列・nice 10)。1 周目で 0 当たりの課題は _zero.txt(直線の先生へ回す)。
#   usage: setsid nohup bash ~/r3x/depth2_after_d6.sh >> ~/data/parc/r3_gen_grid_d8.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; EV=$K/work/evalcfg
say() { echo "$(date '+%m/%d %H:%M') depth2: $*"; }
say "待機: d6 の GRID_BOX_DONE"
until grep -q GRID_BOX_DONE "$P/r3_gen_grid_d6.log" 2>/dev/null; do sleep 120; done
cp ~/r3x/t3_grid_depth_mac7.tsv "$EV/" 2>/dev/null
$HOME/venv_parc/bin/python ~/r3x/depth_next_box.py --out "$EV/t3_grid_depth_box2.tsv" --skip "$EV/t3_grid_depth_mac7.tsv" || { say "★ 表の作成に失敗"; exit 1; }
grep -v '^#' "$EV/t3_grid_depth_box2.tsv" | cut -f1 | grep . > "$EV/t3_grid_depth_box2.txt"
n=$(grep -c . "$EV/t3_grid_depth_box2.txt"); [ "$n" -gt 0 ] || { say "足りない課題が無い"; exit 0; }
say "2 周目: $n 課題 → r3_gen_grid_box2.sh TAG=d8"
cd ~ && TAG=d8 PASS=9 SEED=10 NI=40 NSH=${D8_NSH:-8} NFILE="$EV/t3_grid_depth_box2.tsv" LIST="$EV/t3_grid_depth_box2.txt" bash ~/r3x/r3_gen_grid_box2.sh
say "DEPTH2_DONE"
