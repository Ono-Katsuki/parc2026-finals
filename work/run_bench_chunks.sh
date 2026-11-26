#!/bin/zsh
# ★ 34 タスクを 1 プロセスで回すと 21 本目で痕跡なく落ちた(トレースバック無し=OS に殺された)。
#   env を作り続けると MuJoCo の文脈が溜まる。5 タスクずつ別プロセスに割って回す。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
BENCH=work/t3_bench; CH=work/logs/chunks; mkdir -p $CH
say() { echo "$(date '+%m/%d %H:%M') $*" }
files=(${(f)"$(ls $BENCH/*.bddl)"})
n=${#files}; size=5; i=1; k=0
while (( i <= n )); do
  k=$((k+1)); d=$CH/c$k; rm -rf $d; mkdir -p $d
  for f in ${files[$i,$((i+size-1))]}; do ln -sf "$PWD/$f" "$d/"; done
  m=$(ls $d/*.bddl | wc -l | tr -d ' ')
  say "chunk $k: $m タスク  (RSS $(ps -o rss= -p $(pgrep -f 'policy_server[.]py') | awk '{printf "%.1fGB", $1/1048576}'))"
  venv/bin/python work/eval_t3_policy.py --bddl-dir $d \
    --server-url http://localhost:8011 --limit 0 --episodes 2 --max-steps 300 \
    --out $CH/bench_c$k.json > $CH/bench_c$k.log 2>&1
  rc=$?
  say "  chunk $k rc=$rc  $(grep -oE '★ 成功 [0-9]+/[0-9]+ = [0-9.]+%' $CH/bench_c$k.log | tail -1)"
  [ $rc -ne 0 ] && say "  ★ chunk $k が異常終了。末尾:" && tail -4 $CH/bench_c$k.log
  i=$((i+size))
done
say "CHUNKS_DONE"
cat $CH/bench_c*.json > /dev/null 2>&1
python3 - <<'PY'
import json, glob, collections
rows=[]
for f in sorted(glob.glob("work/logs/chunks/bench_c*.json")):
    try: rows += json.load(open(f))
    except Exception as e: print("読めず", f, e)
meta=json.load(open("work/t3_bench/BENCH.json"))
by=collections.defaultdict(lambda:[0,0])
for r in rows:
    m=meta.get(r["task"],{}).get("mechanism","?")
    by[m][1]+=1; by[m][0]+= (r["done"] and not r["collided"])
print("\n=== 機構別 ===")
for m,(ok,n) in sorted(by.items()): print(f"  {m:18} {ok:3}/{n:3}")
print(f"  {'合計':18} {sum(v[0] for v in by.values()):3}/{sum(v[1] for v in by.values()):3}")
to=[r for r in rows if r["steps"]>=300]; col=[r for r in rows if r["done"] and r["collided"]]
print(f"\n  時間切れ {len(to)}/{len(rows)} / 衝突で落ちた {len(col)}")
import statistics as st
for k in ("obj_lift_max","ee_to_obj_min","obj_to_target","obj_to_target0"):
    v=[r[k] for r in rows if r.get(k) is not None and r[k]>=0]
    if v: print(f"  {k:16} 中央 {st.median(v):.3f}")
PY
