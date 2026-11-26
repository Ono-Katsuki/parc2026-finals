#!/bin/zsh
# 言語を直した生成物で作り直し、65 タスクぶんの初期状態と採取を回す(2026-09-09)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "1) 生成し直し(言語を順方向の指示文から)"
venv/bin/python work/gen_t3_bench.py --out work/t3_pool   --per 999 2>&1 | grep "計 "
venv/bin/python work/gen_t3_bench.py --out work/t3_bench2 --per 12  2>&1 | grep "計 "
say "2) 物差しの成立検査"
venv/bin/python work/validate_t3_bench.py --dir work/t3_bench2 --resets 3 > work/logs/validate_bench2.log 2>&1
grep -E "★ 使える|機構別" work/logs/validate_bench2.log
say "3) 学習候補 = pool - bench2"
venv/bin/python - <<'PY'
from pathlib import Path
import json, collections, shutil, re
pool=Path("work/t3_pool"); held={p.stem for p in Path("work/t3_bench2").glob("*.bddl")}
meta=json.loads((pool/"BENCH.json").read_text()); tr=pool/"train"; tr.mkdir(exist_ok=True)
for f in tr.glob("*.bddl"): f.unlink()
hum={q.stem for q in Path("work/pool_human").glob("*.npz")}
def resolvable(s):
    c=re.sub(r"^[A-E]_","",s)
    if c in hum: return True
    m=re.match(r"^[A-E]_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", s)
    return bool(m and any(h.startswith(m.group(1)+"_") for h in hum))
ok=[]
for p in sorted(pool.glob("*.bddl")):
    if p.stem in held: continue
    shutil.copy(p, tr/p.name)
    if resolvable(p.stem): ok.append(p.stem)
print(f"  物差し {len(held)} / 採取可 {len(ok)}")
print("  機構別:", dict(collections.Counter(meta[s]["mechanism"] for s in ok)))
Path("work/t3_pool/HARVESTABLE.json").write_text(json.dumps(ok, indent=1))
PY

say "4) 初期状態(採取可の全タスク)"
rm -rf work/t3_pool_init; ONLY=$(venv/bin/python -c "
import json;print(','.join(json.load(open('work/t3_pool/HARVESTABLE.json'))))")
venv/bin/python work/make_pool_init.py --dir work/t3_pool/train --out work/t3_pool_init \
  --inits 20 --only "$ONLY" > work/logs/pool_init_full.log 2>&1
grep "★" work/logs/pool_init_full.log

say "5) 採取(掴み狙いの探索つき、1 タスク 15 本)"
rm -rf work/pool_t3_broad; mkdir -p work/pool_t3_broad
venv/bin/python work/harvest_search.py --inits 15 > work/logs/harvest_full.log 2>&1
say "HARVEST_FULL_DONE"
tail -4 work/logs/harvest_full.log
