#!/bin/zsh
# 旧初期状態(bddl サンプル)で採ったタスクを、新しい初期状態(順方向終了状態)で採り直す。
#   ★ DemoGen「有効範囲 = 実演配置の近傍の和集合」。採点が運営の初期状態で行われる以上、
#     学習データの配置分布をそちらに寄せる必要がある。
#   ★ 新規の採取(被覆)が先。これはその後に回す。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
STOP=work/logs/STOP; N=3
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} END{printf "%d", f*ps/1073741824}' }

say "初期状態の作り直しと新規採取の完了を待つ"
while ! grep -q INIT_FWD_DONE work/logs/after_fetch.log 2>/dev/null; do sleep 60; done
while ! grep -q "採取終了" work/logs/night.log 2>/dev/null; do sleep 60; done
say "  前段 完了 / 採取できたタスク $(ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ')"
[ -e "$STOP" ] && { say "★ STOP フラグあり。採り直しをしない"; exit 1; }
[ "$(free_gb)" -ge 10 ] || { say "★ 空き $(free_gb)GB。採り直しをしない"; exit 1; }

# 旧初期状態で採ったタスク = 初期状態ファイルより npz が古いもの
say "採り直し対象を選ぶ(初期状態より古い npz)"
OLD=$(venv/bin/python - <<'PY'
from pathlib import Path
old=[]
for f in Path("work/pool_t3_broad").glob("*__off.npz"):
    stem=f.name[:-9]
    ini=Path("work/t3_pool_init")/f"{stem}.pruned_init"
    if ini.exists() and ini.stat().st_mtime > f.stat().st_mtime:
        old.append(stem)
print(",".join(sorted(old)))
PY
)
n=$(echo $OLD | tr ',' '\n' | grep -c .)
say "  対象 $n タスク"
[ "$n" -eq 0 ] && { say "採り直し不要"; exit 0; }

# CHOSEN から外して採り直させる
venv/bin/python - "$OLD" <<'PY'
import json, sys, glob
from pathlib import Path
old=set(s for s in sys.argv[1].split(",") if s)
for f in ["work/pool_t3_broad/CHOSEN.json"] + glob.glob("work/logs/shard*/CHOSEN.json"):
    p=Path(f)
    if not p.exists(): continue
    d=json.loads(p.read_text())
    for k in old: d.pop(k, None)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False))
print(f"  CHOSEN から {len(old)} 件を外した")
PY
say "採り直し($N 並列)"
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/rshard$i; mkdir -p $sd
  cp work/pool_t3_broad/CHOSEN.json $sd/CHOSEN.json 2>/dev/null
  cp work/pool_t3_broad/grasp_poses.json $sd/grasp_poses.json 2>/dev/null
  venv/bin/python work/harvest_search.py --inits 15 --shard $i/$N --state-dir $sd \
    --only "$OLD" > work/logs/reharvest_s$i.log 2>&1 &
  pids+=($!); sleep 20
done
for p in $pids; do wait $p; done
say "REHARVEST_DONE / 採取できたタスク $(ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ')"
