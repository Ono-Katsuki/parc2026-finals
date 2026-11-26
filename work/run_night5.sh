#!/bin/zsh
# 2026-09-10 夜: データ拡張(π 学習より優先、ユーザー判断)。
#   A) 初期状態を 100 配置へ(append)  B) 採取 3 巡目(新 init のタスク)  C) 採取済み全タスクを 100 配置で採り直し(採用は本数 ≥ 旧)
#   D) 別設定(mag 2.0↔1.5)で 50 配置を別プールへ(軌跡の多様性)
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
say() { echo "$(date '+%m/%d %H:%M') $*" }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "%d", (f+i)*ps/1073741824}' }
while ! grep -q NIGHT4_DONE work/logs/night4.log 2>/dev/null; do sleep 60; done
while ps -Ao args= | grep -qE "^[^ ]*python[^ ]* work/(make_init_synth|harvest_search|rh_official)"; do sleep 30; done
say "night4 完了。A) 初期状態を 100 配置へ"
venv/bin/python - > /tmp/synth100_tasks.txt <<'PY'
from pathlib import Path
imp={l.strip() for l in Path("work/evalcfg/t3_impossible.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
for p in sorted(Path("work/t3_pool/train").glob("*.bddl")):
    if p.stem not in imp: print(p.stem)
PY
pids=()
for i in 1 2 3 4 5 6 7 8; do
  lst=$(awk -v i=$i 'NR%8==i%8' /tmp/synth100_tasks.txt | paste -sd, -); [ -z "$lst" ] && continue
  venv/bin/python work/make_init_synth.py --n 100 --tries 600 --drop 0.003 --append --seed $((500+i)) --tasks "$lst" --out work/t3_pool_init_synth < /dev/null > work/logs/init_synth_f$i.log 2>&1 &
  pids+=($!); sleep 2
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import torch, collections
from pathlib import Path
ns=[len(torch.load(f, weights_only=False)) for f in sorted(Path("work/t3_pool_init_synth").glob("*.pruned_init"))]
print("  init 数分布:", sorted(collections.Counter(min(n,100)//25*25 for n in ns).items()), "タスク数", len(ns))
PY
say "B) 採取 3 巡目(未採取で init のあるタスク、6 並列)"
pids=()
for i in 1 2 3 4 5 6; do
  sd=work/logs/s3shard$i; mkdir -p $sd; cp work/pool_t3_synth/CHOSEN.json $sd/CHOSEN.json; echo '{}' > $sd/grasp_poses.json
  HS_CONFIGS=synth venv/bin/python work/harvest_search.py --inits 50 --probe-pass 2 --init-dir work/t3_pool_init_synth \
    --out work/pool_t3_synth --shard $i/6 --state-dir $sd < /dev/null > work/logs/s3harvest_s$i.log 2>&1 &
  pids+=($!); sleep 6
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob
from pathlib import Path
p=Path("work/pool_t3_synth/CHOSEN.json"); m=json.loads(p.read_text())
for f in sorted(glob.glob("work/logs/s3shard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False)); print("  採取成功", sum(1 for v in m.values() if v.get("harvested")))
PY
say "C) 採取済み全タスクを 100 配置で採り直し(6 並列、採用は本数 ≥ 旧)"
[ "$(mem_gb)" -ge 6 ] || { say "★ メモリ $(mem_gb)GB。中断"; exit 1; }
venv/bin/python work/reharvest50.py --jobs 6 --ladder synth --chosen work/pool_t3_synth/CHOSEN.json --pool work/pool_t3_synth \
  --init-dir work/t3_pool_init_synth --inits 100 --out work/pool_t3_synth100 --adopt --adopt-ratio 1.0 < /dev/null > work/logs/reharvest100.log 2>&1
say "  rc=$? / $(grep -E '★ 差し替え' work/logs/reharvest100.log | tail -1)"
say "D) 別設定(mag 入替)で 50 配置を別プールへ(6 並列)"
venv/bin/python work/reharvest50.py --jobs 6 --ladder synth --alt-mag --chosen work/pool_t3_synth/CHOSEN.json --pool work/pool_t3_synth \
  --init-dir work/t3_pool_init_synth --inits 50 --out work/pool_t3_synth_alt < /dev/null > work/logs/reharvest_alt.log 2>&1
say "  rc=$?"
venv/bin/python - <<'PY'
import numpy as np, glob
for d in ("work/pool_t3_synth", "work/pool_t3_synth_alt"):
    L=[]; nt=0
    for f in glob.glob(f"{d}/*.npz"):
        z=np.load(f, allow_pickle=True); ls=[len(z[k]) for k in z.files if k.startswith("action_")]; L+=ls; nt+=1
    L=np.array(L); print(f"  {d}: {nt} タスク {len(L)} 本 / 長さ中央 {int(np.median(L)) if len(L) else 0} p90 {int(np.percentile(L,90)) if len(L) else 0}")
PY
say "NIGHT5_DONE"
