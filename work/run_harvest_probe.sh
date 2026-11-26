#!/bin/zsh
# 生成した逆転タスクに手続き採取が通るかを 6 タスクで測る(2026-09-09)。
#   1 サーバ 1 クライアントの制約は無い(採取は方策モデルを使わない)が、
#   評価が走っている間は sim を増やさない(21本目で黙って殺された件と同じ轍)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "評価(ベンチ chunk / 対照)の終了を待つ"
while pgrep -f "eval_t3_policy[.]py" > /dev/null || pgrep -f "run_bench_chunks[.]sh" > /dev/null \
   || pgrep -f "run_ctrl_noinit[.]sh" > /dev/null; do sleep 60; done
say "評価 完了"

# 借用元の人手デモが **完全一致** で引けるものから、機構をばらして 6 本選ぶ
PROBE=$(venv/bin/python - <<'PY'
from pathlib import Path
import json, re, collections
hum={q.stem for q in Path("work/pool_human").glob("*.npz")}
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
cand=[p.stem for p in sorted(Path("work/t3_pool/train").glob("*.bddl"))
      if re.sub(r"^[A-E]_","",p.stem) in hum]
by=collections.defaultdict(list)
for s in cand: by[meta[s]["mechanism"]].append(s)
out=[]
while len(out)<6:
    added=False
    for m in sorted(by):
        if by[m] and len(out)<6: out.append(by[m].pop(0)); added=True
    if not added: break
print(",".join(out))
PY
)
say "対象: $PROBE"

say "1) 初期状態を作る"
venv/bin/python work/make_pool_init.py --dir work/t3_pool/train --out work/t3_pool_init \
  --inits 20 --only "$PROBE" > work/logs/pool_init_probe.log 2>&1
tail -3 work/logs/pool_init_probe.log

say "2) 手続き採取"
venv/bin/python work/rh_official.py --bddl-dir work/t3_pool/train \
  --init-dir work/t3_pool_init --tasks "$PROBE" --inits 20 \
  --out work/pool_t3_broad > work/logs/harvest_probe.log 2>&1
say "HARVEST_PROBE_DONE rc=$?"
grep -E "成功|借用元|飛ばす|★" work/logs/harvest_probe.log | tail -20
ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l
