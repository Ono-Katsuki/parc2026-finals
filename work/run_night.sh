#!/bin/zsh
# 夜間: A 優先の初期状態生成 → 採取(3 並列)→ π 学習(2026-09-09 夜、被覆戦略版)。
#   ★ 方針転換: 汎化でなく**被覆**。「暗記の仕方は分かっている(4 タスクで 79/100)ので、
#     暗記させるタスク数を増やす」。A 型は公式と init/goal 完全一致を確認済みで、
#     配布 4 本も全部 A。D/E は機構名からの推測なので後回し。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
LOCK=work/logs/night.lock; STOP=work/logs/STOP; N=3
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} END{printf "%d", f*ps/1073741824}' }
ntask()   { ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ' }
gate() {
  [ -e "$STOP" ] && { say "★ STOP フラグあり。$3 を実行しない"; return 1; }
  local f=$(free_gb) m=$(mem_gb)
  [ "$f" -ge "$1" ] || { say "★ 空き ${f}GB < $1GB。$3 を実行しない"; return 1; }
  [ "$m" -ge "$2" ] || { say "★ メモリ free ${m}GB < $2GB。$3 を実行しない"; return 1; }
  say "  ゲート通過: 空き ${f}GB / メモリ free ${m}GB"
}
trap 'rm -f $LOCK' EXIT INT TERM
rm -f $STOP; echo $$ > $LOCK

say "=== 0) 初期状態が無い A タスクを作る ==="
gate 10 6 "初期状態" || exit 1
ONLY=$(venv/bin/python - <<'PY'
import json
from pathlib import Path
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
h=json.loads(Path("work/t3_pool/HARVESTABLE.json").read_text())
init={p.stem for p in Path("work/t3_pool_init").glob("*.pruned_init")}
need=[s for s in h if meta.get(s,{}).get("mechanism","").startswith("A") and s not in init]
print(",".join(need))
PY
)
if [ -n "$ONLY" ]; then
  say "  対象 $(echo $ONLY | tr ',' '\n' | grep -c .) タスク"
  venv/bin/python work/make_pool_init.py --dir work/t3_pool/train --out work/t3_pool_init \
    --inits 20 --only "$ONLY" > work/logs/pool_init_A.log 2>&1
  grep "★" work/logs/pool_init_A.log
fi

say "=== 1) 採取($N 並列、A 型を出し切ってから E/D) ==="
gate 10 8 "採取" || exit 1
say "  開始時点で $(ntask) タスク採取済み"
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/shard$i; mkdir -p $sd
  cp work/pool_t3_broad/CHOSEN.json $sd/CHOSEN.json 2>/dev/null
  cp work/pool_t3_broad/grasp_poses.json $sd/grasp_poses.json 2>/dev/null
  venv/bin/python work/harvest_search.py --inits 15 --shard $i/$N --state-dir $sd \
    > work/logs/harvest_s$i.log 2>&1 &
  pids+=($!); say "  シャード $i 起動 (pid $!)"; sleep 20
done
for p in $pids; do wait $p; done
say "採取終了 / 採取できたタスク $(ntask)"
venv/bin/python - <<'PY'
import json, glob
from pathlib import Path
m = {}
p = Path("work/pool_t3_broad/CHOSEN.json")
if p.exists(): m.update(json.loads(p.read_text()))
for f in sorted(glob.glob("work/logs/shard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
meta = json.loads(Path("work/t3_pool/BENCH.json").read_text())
ok = [k for k, v in m.items() if v.get("harvested")]
import collections
print(f"  採取成功 {len(ok)} / 機構別 {dict(collections.Counter(meta.get(s,{}).get('mechanism','?')[0] for s in ok))}")
PY

n=$(ntask)
[ "$n" -ge 25 ] || { say "★ 採取 $n タスクは少なすぎる(25 以上が条件)。π 学習へ進まない"; exit 1; }
say "=== 2) π 学習(ゲート実験: 4 タスク版 chain10 と step を揃えた統制比較) ==="
gate 22 12 "π 学習" || exit 1
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench|旧 holdout|逆転 .* 順方向|checkpoint sha" work/logs/pi_broad_chain.log | tail -8
say "NIGHT_DONE"
