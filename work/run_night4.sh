#!/bin/zsh
# 2026-09-10 夕〜夜: 合成 init 採取(1 巡目)と 3 巡目 init 生成の完了を待つ → 採取 2 巡目(未採取+誤分類の再採取)
#   → CHOSEN 統合 → π 学習(run_pi_synth.sh: 合成プール + 旧プール + 順方向 replay)→ 公式/ベンチ評価。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
N=${N:-6}
say() { echo "$(date '+%m/%d %H:%M') $*" }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "%d", (f+i)*ps/1073741824}' }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
while ! grep -q SYNTH_HARVEST_DONE work/logs/synth_harvest.log 2>/dev/null; do sleep 60; done
while ps -Ao args= | grep -q "^[^ ]*python[^ ]* work/make_init_synth.py"; do sleep 60; done
say "1 巡目採取と 3 巡目 init 生成が完了"
# 誤分類(SCENE10 close_drawer+bowl on top)は fast で採り直すため CHOSEN から外す
venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path("work/pool_t3_synth/CHOSEN.json"); m=json.loads(p.read_text())
t="A_KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it"
if t in m and m[t].get("config")=="drawer_bowl":
    Path("work/pool_t3_synth_bak").mkdir(exist_ok=True)
    f=Path(f"work/pool_t3_synth/{t}__off.npz")
    if f.exists(): f.rename(Path("work/pool_t3_synth_bak")/f"{t}__off.drawer_bowl.npz")
    m[t]={"config":None,"harvested":False}
    p.write_text(json.dumps(m, indent=2, ensure_ascii=False)); print("  SCENE10 を再採取対象に")
ok=sum(1 for v in m.values() if v.get("harvested")); print(f"  1 巡目 採取済 {ok}")
PY
say "=== 採取 2 巡目(${N} 並列) ==="
[ "$(mem_gb)" -ge 6 ] || { say "★ メモリ $(mem_gb)GB。中断"; exit 1; }
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/s2shard$i; mkdir -p $sd
  cp work/pool_t3_synth/CHOSEN.json $sd/CHOSEN.json; echo '{}' > $sd/grasp_poses.json
  HS_CONFIGS=synth venv/bin/python work/harvest_search.py --inits 50 --probe-pass 2 \
    --init-dir work/t3_pool_init_synth --out work/pool_t3_synth --shard $i/$N --state-dir $sd \
    < /dev/null > work/logs/s2harvest_s$i.log 2>&1 &
  pids+=($!); say "  シャード $i 起動"; sleep 6
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob, collections
from pathlib import Path
p=Path("work/pool_t3_synth/CHOSEN.json"); m=json.loads(p.read_text())
for f in sorted(glob.glob("work/logs/s2shard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
ok=[k for k,v in m.items() if v.get("harvested")]
print(f"  ★ 採取成功 {len(ok)} / 機構別 {dict(collections.Counter(k[0] for k in ok))}")
import numpy as np
L=[]; nt=0
for f in glob.glob("work/pool_t3_synth/*.npz"):
    z=np.load(f, allow_pickle=True); ls=[len(z[k]) for k in z.files if k.startswith("action_")]; L+=ls; nt+=1
L=np.array(L); print(f"  プール: {nt} タスク {len(L)} 本 / 長さ中央 {int(np.median(L))} p90 {int(np.percentile(L,90))} 最大 {L.max()} / 200 超 {(L>200).sum()} 本")
PY
say "採取 2 巡目終了 / タスク $(ls work/pool_t3_synth/*.npz | wc -l | tr -d ' ')"
n=$(ls work/pool_t3_synth/*.npz | wc -l | tr -d ' ')
[ "$n" -ge 30 ] || { say "★ 採取 $n は少なすぎる。π へ進まない"; exit 1; }
[ "$(free_gb)" -ge 22 ] || { say "★ 空き $(free_gb)GB。π へ進まない"; exit 1; }
[ "$(mem_gb)" -ge 12 ] || { say "★ メモリ $(mem_gb)GB。π へ進まない"; exit 1; }
say "=== π 学習(合成+旧+順方向) ==="
zsh work/run_pi_synth.sh > work/logs/pi_synth_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench|checkpoint sha|掴めた" work/chain_synth.log | tail -8
say "NIGHT4_DONE"
