#!/bin/zsh
# 合成初期状態の 2 巡目: 1 巡目で 30 本未満のタスク(不可リスト除く)を、落下 3mm・試行 500 で補充(--append)。終わったら SYNTH_ALL_DONE。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
say() { echo "$(date '+%m/%d %H:%M') $*" }
while ps -Ao args= | grep -q "^[^ ]*python[^ ]* work/make_init_synth.py"; do sleep 20; done
say "1 巡目終了: $(ls work/t3_pool_init_synth/*.pruned_init | wc -l | tr -d ' ') タスク分"
venv/bin/python - > /tmp/synth2_tasks.txt <<'PY'
import torch, numpy as np
from pathlib import Path
imp={l.strip() for l in Path("work/evalcfg/t3_impossible.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
for p in sorted(Path("work/t3_pool/train").glob("*.bddl")):
    if p.stem in imp: continue
    f=Path("work/t3_pool_init_synth")/f"{p.stem}.pruned_init"
    n=len(torch.load(f, weights_only=False)) if f.exists() else 0
    if n<30: print(p.stem)
PY
say "2 巡目対象 $(grep -c . /tmp/synth2_tasks.txt) タスク: $(head -c 300 /tmp/synth2_tasks.txt | tr '\n' ' ')"
pids=()
for i in 1 2 3 4 5 6 7 8; do
  lst=$(awk -v i=$i 'NR%8==i%8' /tmp/synth2_tasks.txt | paste -sd, -); [ -z "$lst" ] && continue
  venv/bin/python work/make_init_synth.py --n 50 --tries 500 --drop 0.003 --append --seed $((100+i)) --tasks "$lst" --out work/t3_pool_init_synth < /dev/null > work/logs/init_synth_c$i.log 2>&1 &
  pids+=($!); sleep 2
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import torch
from pathlib import Path
ns=[]
for f in sorted(Path("work/t3_pool_init_synth").glob("*.pruned_init")): ns.append(len(torch.load(f, weights_only=False)))
import collections
print("  init 数分布:", sorted(collections.Counter(min(n,50)//10*10 for n in ns).items()), "タスク数", len(ns))
PY
touch work/logs/SYNTH_ALL_DONE
say "SYNTH2_DONE"
