#!/bin/zsh
# E の行き先を直したので生成物を作り直し、設定探索つき採取を 8 タスクで試す(2026-09-09)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "1) 生成し直し(E の行き先を『物が載る物』に限定)"
venv/bin/python work/gen_t3_bench.py --out work/t3_pool  --per 999 2>&1 | grep -E "候補|計 "
venv/bin/python work/gen_t3_bench.py --out work/t3_bench2 --per 12  2>&1 | grep -E "候補|計 "

say "2) 物差し(bench2)の成立検査"
venv/bin/python work/validate_t3_bench.py --dir work/t3_bench2 --resets 3 > work/logs/validate_bench2.log 2>&1
grep -E "★ 使える|機構別|落とした" work/logs/validate_bench2.log

say "3) 学習候補 = pool - bench2"
venv/bin/python - <<'PY'
from pathlib import Path
import json, collections, shutil, re
pool=Path("work/t3_pool"); held={p.stem for p in Path("work/t3_bench2").glob("*.bddl")}
meta=json.loads((pool/"BENCH.json").read_text())
tr=pool/"train"; tr.mkdir(exist_ok=True)
for f in tr.glob("*.bddl"): f.unlink()
hum={q.stem for q in Path("work/pool_human").glob("*.npz")}
def resolvable(s):
    c=re.sub(r"^[A-E]_","",s)
    if c in hum: return True
    m=re.match(r"^[A-E]_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", s)
    return bool(m and any(h.startswith(m.group(1)+"_") for h in hum))
n=0; ok=[]
for p in sorted(pool.glob("*.bddl")):
    if p.stem in held: continue
    shutil.copy(p, tr/p.name); n+=1
    if resolvable(p.stem): ok.append(p.stem)
print(f"  物差し {len(held)} / 学習候補 {n} / うち採取可 {len(ok)}")
print("  採取可の機構別:", dict(collections.Counter(meta[s]["mechanism"] for s in ok)))
Path("work/t3_pool/HARVESTABLE.json").write_text(json.dumps(ok, indent=1))
PY

say "4) 8 タスクぶんの初期状態"
PROBE=$(venv/bin/python - <<'PY'
import json, collections
from pathlib import Path
ok=json.loads(Path("work/t3_pool/HARVESTABLE.json").read_text())
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
by=collections.defaultdict(list)
for s in ok: by[meta[s]["mechanism"]].append(s)
out=[]
while len(out)<8:
    added=False
    for m in sorted(by):
        if by[m] and len(out)<8: out.append(by[m].pop(0)); added=True
    if not added: break
print(",".join(out))
PY
)
say "  対象: $PROBE"
venv/bin/python work/make_pool_init.py --dir work/t3_pool/train --out work/t3_pool_init \
  --inits 20 --only "$PROBE" > work/logs/pool_init_v2.log 2>&1
tail -2 work/logs/pool_init_v2.log

say "5) 設定探索つき採取"
rm -rf work/pool_t3_broad; mkdir -p work/pool_t3_broad
venv/bin/python work/harvest_search.py --only "$PROBE" --inits 20 > work/logs/harvest_search_v2.log 2>&1
say "HARVEST_V2_DONE"
tail -6 work/logs/harvest_search_v2.log
