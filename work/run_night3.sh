#!/bin/zsh
# 2026-09-10 深夜 night3: 「多様性と速度も妥協しない」
#   night2 の採り直し終了 + 人手デモ 50 本化(fetch_50)を待つ → 初期配置 50 個を作り直す(4 分割)
#   → 採取済み全タスクを 50 配置で採り直し(遅いタスクは並進 1.5 倍)→ 本数が減らないものだけ差し替え
#   → STOP 解除 → π 学習(run_pi_broad.sh)
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
STOP=work/logs/STOP; J=${J:-4}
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
say "night2 の採り直し終了と fetch_50 の完了を待つ"
while ! grep -qE "採り直し終了|少なすぎる" work/logs/night2.log 2>/dev/null; do sleep 60; done
while ps -Ao args= | grep -q "^[^ ]*python[^ ]* work/harvest_search.py"; do sleep 30; done
say "night2 終了: $(grep -E '採り直し終了' work/logs/night2.log | tail -1)"
while ! grep -q FETCH_50_DONE work/logs/fetch_50.log 2>/dev/null; do sleep 60; done
say "fetch_50: $(grep FETCH_50_DONE work/logs/fetch_50.log)"
# 採り直しで新たに採れたタスクの順方向デモも 50 本化(2 回目は差分だけ)
zsh work/fetch_50.sh >> work/logs/fetch_50b.log 2>&1 < /dev/null
say "fetch_50 2回目: $(grep FETCH_50_DONE work/logs/fetch_50b.log | tail -1)"

say "=== 初期配置 50 個(${J} 分割) ==="
gate 10 6 "初期配置" || exit 1
mkdir -p work/t3_pool_init50
venv/bin/python - <<'PY' > /tmp/init50_tasks.txt
import json, glob
from pathlib import Path
m = {}
for f in ["work/pool_t3_broad/CHOSEN.json"] + sorted(glob.glob("work/logs/nshard*/CHOSEN.json")):
    if Path(f).exists():
        for k, v in json.loads(Path(f).read_text()).items():
            if v.get("harvested"): m[k] = v
print("\n".join(sorted(m)))
PY
say "  対象 $(grep -c . /tmp/init50_tasks.txt) タスク"
pids=()
for i in $(seq 1 $J); do
  lst=$(awk -v i=$i -v n=$J 'NR%n==i%n' /tmp/init50_tasks.txt | paste -sd, -)
  [ -z "$lst" ] && continue
  venv/bin/python work/make_init_from_forward.py --inits 50 --out work/t3_pool_init50 --tasks "$lst" \
    < /dev/null > work/logs/init50_s$i.log 2>&1 &
  pids+=($!); sleep 5
done
for p in $pids; do wait $p; done
say "  初期配置 50 個: $(ls work/t3_pool_init50/*.pruned_init 2>/dev/null | wc -l | tr -d ' ') 個"

say "=== 50 配置で採り直し(${J} 並列、遅いタスクは並進 1.5 倍) ==="
gate 10 6 "採り直し50" || exit 1
venv/bin/python work/reharvest50.py --jobs $J --adopt < /dev/null > work/logs/reharvest50.log 2>&1
say "  rc=$? / $(grep -E '★ 差し替え' work/logs/reharvest50.log | tail -1)"
venv/bin/python - <<'PY'
import numpy as np, glob
L=[]; nt=0
for f in glob.glob("work/pool_t3_broad/*.npz"):
    z=np.load(f, allow_pickle=True); ls=[len(z[k]) for k in z.files if k.startswith("action_")]; L+=ls; nt+=1
L=np.array(L); print(f"  プール: {nt} タスク {len(L)} 本 / 長さ中央 {int(np.median(L))} p90 {int(np.percentile(L,90))} 最大 {L.max()}")
PY
say "採り直し50 終了 / タスク $(ntask)"

n=$(ntask)
[ "$n" -ge 27 ] || { say "★ 採取 $n は少なすぎる。π 学習へ進まない"; exit 1; }
rm -f "$STOP"
say "=== π 学習 ==="
gate 22 12 "π 学習" || exit 1
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench|逆転 .* 順方向|checkpoint sha" work/logs/pi_broad_chain.log | tail -6
say "NIGHT3_DONE"
