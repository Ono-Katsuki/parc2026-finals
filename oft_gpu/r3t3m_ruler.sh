#!/bin/bash
# ★ 11/01 r3t3m の物差し g60: 手本のある格子のマス(5 本以上)から 60 課題(型の比で層別・種 11)× 学習に使っていない初期状態(make_init_grid 種 9、1 本)。
#   全網羅の方針(ユーザーの指示)で測るべきは「覚えたマスを、初めて見る配置・見た目で解けるか」
#   → 評価は --cond-hard(照明/背景+カメラ+ノイズを全部)+ この init。物差しのために課題を学習から抜かない(初期状態で分ける、ユーザー方針)。
#   入力 /work/mix_r3_r3t3m/R3T3M_MIX.json(r3t3m_data.sh)。出力 /work/t3_g60_bddl(symlink)・/work/t3_g60_init・~/data/parc/r3t3m_g60.txt
#   (init は ~/data/parc/t3_g60_init にも写す = 次のセッションでも同じ物差し)。
#   usage: bash ~/r3x/r3t3m_ruler.sh >> ~/data/parc/r3t3m_ruler.log 2>&1
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; MIX=${R3T3M_MIX:-/work/mix_r3_r3t3m}
B=/work/t3_g60_bddl; I=/work/t3_g60_init; L=$P/r3t3m_g60.txt; N=${R3T3M_G60_N:-60}
say() { echo "$(date '+%m/%d %H:%M') r3t3m_ruler: $*"; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1
[ -e "$HOME/dev/PARC2026_final" ] || { mkdir -p "$HOME/dev"; ln -sfn /work/finrepo "$HOME/dev/PARC2026_final"; }
if [ -s "$P/t3_g60_init/.list" ] && [ ! -s "$L" ]; then cp "$P/t3_g60_init/.list" "$L"; fi
if [ ! -s "$L" ]; then
  [ -s "$MIX/R3T3M_MIX.json" ] || { say "★ $MIX/R3T3M_MIX.json が無い(r3t3m_data.sh が先)"; exit 1; }
  "$PY" - "$MIX/R3T3M_MIX.json" "$K/work/t3_grid/BENCH.json" "$N" > "$L" <<'PY'
import json, random, sys
from collections import defaultdict
cells = json.load(open(sys.argv[1]))["cells"]; bench = json.load(open(sys.argv[2])); n = int(sys.argv[3])
ok = sorted(t for t, c in cells.items() if c >= 5 and t in bench)
by = defaultdict(list)
for t in ok:
    by[bench[t]["grid"].get("cell_type", t[0])].append(t)
rng = random.Random(11); pick = []
for k in sorted(by):                      # 型の比で層別(最低 1)
    m = max(1, round(n * len(by[k]) / len(ok)))
    pick += rng.sample(by[k], min(m, len(by[k])))
rng.shuffle(pick)
print("\n".join(sorted(pick[:n])))
PY
fi
say "物差し g60 = $(grep -c . "$L") 課題($L)"
rm -rf "$B"; mkdir -p "$B" "$I"
while read -r t; do ln -sfn "$K/work/t3_grid/$t.bddl" "$B/$t.bddl"; done < "$L"
[ -d "$P/t3_g60_init" ] && cp -n "$P/t3_g60_init/"*.pruned_init "$I/" 2>/dev/null
cd "$K"
for i in 0 1 2; do
  awk -v i=$i '(NR - 1) % 3 == i' "$L" > "/work/g60_init_$i.txt"
  nice -n 5 "$PY" work/make_init_grid.py --tasks-file "/work/g60_init_$i.txt" --out "$I" --n 1 --tries 60 --seed 9 --only-missing --scan --borrow \
    > "/work/g60_init_$i.log" 2>&1 &
done
wait
n_ok=$(ls "$I" | grep -c pruned_init)
say "init $n_ok / $(grep -c . "$L") 課題"
mkdir -p "$P/t3_g60_init"; cp -n "$I/"*.pruned_init "$P/t3_g60_init/" 2>/dev/null; cp "$L" "$P/t3_g60_init/.list"
say "R3T3M_RULER_DONE"
