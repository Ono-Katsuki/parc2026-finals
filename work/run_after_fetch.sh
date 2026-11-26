#!/bin/zsh
# デモ取得の完了を待って、A 型全部の初期状態を**順方向終了状態**から作り直す(2026-09-09 夜)。
#   ★ bddl サンプリングは籠・トレイ族で 0/50。順方向デモの終了状態なら 20/20(実測)。
#     運営の .pruned_init も同じ作り方と推測(注入すると全物体 0.00mm)。
#   ★ 既存の初期状態も**作り直す**。サンプル由来より順方向終了状態の方が採点に近い。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "デモ取得の完了を待つ"
while ! grep -q FETCH_A_DONE work/logs/fetch_A.log 2>/dev/null; do sleep 60; done
say "デモ取得 完了"
grep -E "FETCH_A_DONE|A 型 .* 人手デモ" work/logs/fetch_A.log | tail -2

say "A 型の初期状態を順方向終了状態から作る(既存も上書き)"
ONLY=$(venv/bin/python - <<'PY'
import json, re
from pathlib import Path
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
h=json.loads(Path("work/t3_pool/HARVESTABLE.json").read_text())
hum={p.stem for p in Path("work/pool_human").glob("*.npz")}
# 人手デモが揃った A 型だけ(順方向終了状態が作れるもの)
sel=[s for s in h if meta.get(s,{}).get("mechanism","").startswith("A")
     and re.sub(r"^[A-E]_","",s) in hum]
print(",".join(sel))
PY
)
n=$(echo $ONLY | tr ',' '\n' | grep -c .)
say "  対象 $n タスク"
[ "$n" -eq 0 ] && { say "★ 対象なし"; exit 1; }
venv/bin/python work/make_init_from_forward.py --tasks "$ONLY" --inits 20 \
  > work/logs/init_from_fwd2.log 2>&1
grep -E "★|✓" work/logs/init_from_fwd2.log | tail -6
say "INIT_FWD_DONE"
venv/bin/python - <<'PY'
import json
from pathlib import Path
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
init={p.stem for p in Path("work/t3_pool_init").glob("*.pruned_init")}
A=[s for s in meta if meta[s].get("mechanism","").startswith("A")]
print(f"  A 型 {len(A)} 本 / 初期状態あり {sum(1 for s in A if s in init)}")
PY
