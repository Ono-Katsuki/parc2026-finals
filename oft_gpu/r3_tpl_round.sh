#!/bin/bash
# ★ 10/30 夜 移植の 1 周(穴を数え直す → 見た目の変種は再生・RIS は寄せてから再生 → 回す)。記録 records/2026-10-30/r3x.md「手本の移植」。
#   usage: r3_tpl_round.sh <名前> <T|L90> [並列数 3] [nice 10]
#     T  : T1/T2(tc.json)。穴 = dgte・tfill・dggv・tpl* のどれにも採点の条件の成功が無い課題(r3_holes.py が r3holes_T1/T2.txt を書き直す)
#     L90: LIBERO-90 の変種(tc_l90.json)。元は dggv90_i0(gvSS の L90)、穴は $P/r3holes_L90.txt(ここで書く。T1/T2 の穴の一覧には触らない)
#   出力 r3gen/tpl<名前>v_i0(見た目)・tpl<名前>r_i0(RIS)。L90 の出力は名前に 90 を含めること(make_mix は tpl 接頭辞で拾う)
set -uo pipefail
NAME=$1; TR=$2; NP=${3:-3}; NI=${4:-10}
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; KIT=/work/kit
cd /work
say() { echo "$(date '+%m/%d %H:%M:%S') $*"; }
if [ "$TR" = T ]; then
  TC=$KIT/work/evalcfg/tc.json
  GENS="dgte_i0 tfill_i0 dggv_i0 $(cd $P/r3gen && ls -d tpl*_i0 2>/dev/null | grep -v 90 | tr '\n' ' ')"
  say "穴を数え直す(元 $GENS)"
  nice -n $NI $PY ~/r3x/r3_holes.py $TC $P --gens $GENS | tail -12
  HOLES="r3holes_T1.txt r3holes_T2.txt"; SRC="dgte_i0 tfill_i0 dggv_i0"
else
  TC=$KIT/work/evalcfg/tc_l90.json
  nice -n $NI $PY - "$P" "$TC" <<'PY'
import glob, json, sys, collections
import numpy as np
P, tc = sys.argv[1], json.load(open(sys.argv[2]))
cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}
ok = set(); tried = set()
for d in ["dggv90_i0"] + [d.rsplit("/", 1)[1] for d in glob.glob(f"{P}/r3gen/tpl*90*_i0")]:
    for f in glob.glob(f"{P}/r3gen/{d}/*.npz"):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        e = m["episodes"][0]; tried.add(m["task_id"])
        if e.get("success") and not e.get("collided") and int(e.get("steps") or 999) <= 300:
            ok.add(m["task_id"])
holes = sorted(t for t in cat if t not in ok)
open(f"{P}/r3holes_L90.txt", "w").write("\n".join(holes) + "\n")
c = collections.Counter(cat[t] for t in ok)
print(f"L90: {len(cat)} 課題 → 埋まった {len(ok)}({len(ok)/len(cat)*100:.1f}%)・試した {len(tried)}・穴 {len(holes)}  {dict(c)}")
PY
  HOLES="r3holes_L90.txt"; SRC="dggv90_i0"
fi
nice -n $NI $PY ~/r3x/r3_transplant.py $P $TC --gens $SRC --holes $HOLES --out tpl${NAME}v | tail -3
nice -n $NI $PY ~/r3x/r3_transplant.py $P $TC --gens $SRC --holes $HOLES --cats 'Robot Initial States' --home --out tpl${NAME}r | tail -3
# 物体配置は邪魔な物を足しただけの変種(_add_N)だけ(元の行動列が通るのは 3/11、配置を変えた変種は 0/13)
nice -n $NI $PY ~/r3x/r3_transplant.py $P $TC --gens $SRC --holes $HOLES --cats 'Objects Layout' --only-re '_add_[0-9]+$' --out tpl${NAME}o | tail -3
for k in v r o; do
  [ -s "$P/tpl${NAME}$k.txt" ] && [ "$(grep -c . "$P/tpl${NAME}$k.txt")" -gt 0 ] || continue
  # ★ 収集器は PARC_TC を見る → L90 は課題表を差し替えて回す
  PARC_TC_OVERRIDE=$TC nice -n $NI bash ~/r3x/r3_transplant.sh tpl${NAME}$k $NP | tail -2
done
say "TPL_ROUND_DONE $NAME $TR"
