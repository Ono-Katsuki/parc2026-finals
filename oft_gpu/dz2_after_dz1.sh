#!/bin/bash
# ★ 11/01 直線の先生の 1 回目(TAG=dz1、手本 0 本の 88 マス)で新しく埋まったマスに、深さを足す(TAG=dz2)。記録 records/2026-10-30/r3x.md。
#   dz1 の summary で 1 本以上成功した課題 → init を新しい種(12)で 1 課題 12 本 → 直線の先生(DIRECT=1)・3 並列。
#   全網羅の方針(1 マス十数本・初めて見る配置で解けるように)。dz1 の GRID_BOX_DONE を待ってから。
#   usage: setsid nohup bash ~/r3x/dz2_after_dz1.sh >> ~/data/parc/r3_gen_grid_dz2.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; EV=$K/work/evalcfg
say() { echo "$(date '+%m/%d %H:%M') dz2: $*"; }
say "待機: dz1 の GRID_BOX_DONE"
until grep -q GRID_BOX_DONE "$P/r3_gen_grid_dz1.log" 2>/dev/null; do sleep 120; done
$HOME/venv_parc/bin/python - "$P/pool_t3g1101_dz1a" "$P/pool_t3g1101_dz1b" > "$EV/t3_grid_dz2.txt" <<'PY'
import glob, json, sys
ok = sorted({r["task"] for d in sys.argv[1:] for f in glob.glob(d + "/summary_*.json") for r in json.load(open(f)) if r["ok"]})
print("\n".join(ok))
PY
n=$(grep -c . "$EV/t3_grid_dz2.txt"); [ "$n" -gt 0 ] || { say "dz1 で成功した課題が無い"; exit 0; }
say "dz1 で埋まった $n 課題に深さ → r3_gen_grid_box2.sh TAG=dz2(直線の先生・init 12 本・種 12)"
cd ~ && TAG=dz2 PASS=10 SEED=12 NI=12 NSH=${DZ2_NSH:-3} DIRECT=1 TRIES=60 LIST="$EV/t3_grid_dz2.txt" bash ~/r3x/r3_gen_grid_box2.sh
say "DZ2_DONE"
