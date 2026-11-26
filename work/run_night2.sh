#!/bin/zsh
# 2026-09-10 深夜: 籠/トレイ族の直し(高い経路 + 容器ごと持ち上げる把持候補の除外)で
#   失敗タスクだけ採り直し → CHOSEN 統合 → π 学習。run_final_night.sh の後段の写し。
#   前提: run_final_night.sh の採取は完了済み(harvest_search が居ない)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
STOP=work/logs/STOP; N=${N:-4}
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "%d", (f+i)*ps/1073741824}' }
ntask()   { ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ' }
gate() {
  [ -e "$STOP" ] && { say "★ STOP フラグあり。$3 を実行しない"; return 1; }
  local f=$(free_gb) m=$(mem_gb)
  [ "$f" -ge "$1" ] || { say "★ 空き ${f}GB < $1GB。$3 を実行しない"; return 1; }
  [ "$m" -ge "$2" ] || { say "★ メモリ free ${m}GB < $2GB。$3 を実行しない"; return 1; }
  say "  ゲート通過: 空き ${f}GB / メモリ free ${m}GB"
}
while ps -Ao args= | grep -q "^[^ ]*python[^ ]* work/harvest_search.py"; do say "前の採取が残っている。待つ"; sleep 60; done

say "=== 採り直し(${N} 並列、失敗タスクのみ、梯子=night2) ==="
gate 12 6 "採り直し" || exit 1
say "  開始時点 $(ntask) タスク"
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/nshard$i; mkdir -p $sd
  cp work/pool_t3_broad/CHOSEN.json $sd/CHOSEN.json
  cp work/pool_t3_broad/grasp_poses.json $sd/grasp_poses.json 2>/dev/null
  HS_CONFIGS=night2 venv/bin/python work/harvest_search.py --inits 20 --probe-pass 1 \
    --only basket,tray --shard $i/$N --state-dir $sd < /dev/null > work/logs/nharvest_s$i.log 2>&1 &
  pids+=($!); say "  シャード $i 起動"; sleep 8
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob, collections
from pathlib import Path
m = {}
p = Path("work/pool_t3_broad/CHOSEN.json")
if p.exists(): m.update(json.loads(p.read_text()))
for f in sorted(glob.glob("work/logs/nshard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
meta = json.loads(Path("work/t3_pool/BENCH.json").read_text())
ok = [k for k, v in m.items() if v.get("harvested")]
print(f"  ★ 採取成功 {len(ok)} / 機構別 {dict(collections.Counter(meta.get(s,{}).get('mechanism','?')[0] for s in ok))}")
PY
say "採り直し終了 / 採取できたタスク $(ntask)"

n=$(ntask)
[ "$n" -ge 30 ] || { say "★ 採取 $n は少なすぎる。π 学習へ進まない"; exit 1; }
say "=== π 学習 ==="
gate 22 12 "π 学習" || exit 1
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench|逆転 .* 順方向|checkpoint sha" work/logs/pi_broad_chain.log | tail -6
say "NIGHT2_DONE"
