#!/bin/zsh
# 2026-09-10 昼: 合成初期状態(公式と同じ分布)で全タスクを採り直す。族別の梯子(HS_CONFIGS=synth)、8 並列。
#   不可リスト(work/evalcfg/t3_impossible.txt)は飛ばす。出力は work/pool_t3_synth(旧プールは残す)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
N=${N:-8}
say() { echo "$(date '+%m/%d %H:%M') $*" }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "%d", (f+i)*ps/1073741824}' }
say "合成初期状態の生成完了を待つ"
while [ ! -f work/logs/SYNTH_ALL_DONE ]; do sleep 30; done
say "初期状態: $(ls work/t3_pool_init_synth/*.pruned_init | wc -l | tr -d ' ') タスク分"
mkdir -p work/pool_t3_synth
[ "$(mem_gb)" -ge 6 ] || { say "★ メモリ $(mem_gb)GB。中断"; exit 1; }
say "=== 採取(${N} 並列、梯子=synth、init=synth) ==="
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/sshard$i; mkdir -p $sd; echo '{}' > $sd/CHOSEN.json; echo '{}' > $sd/grasp_poses.json
  HS_CONFIGS=synth venv/bin/python work/harvest_search.py --inits 50 --probe-pass 2 \
    --init-dir work/t3_pool_init_synth --out work/pool_t3_synth --shard $i/$N --state-dir $sd \
    < /dev/null > work/logs/sharvest_s$i.log 2>&1 &
  pids+=($!); say "  シャード $i 起動"; sleep 6
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob, collections
from pathlib import Path
m = {}
for f in sorted(glob.glob("work/logs/sshard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
Path("work/pool_t3_synth/CHOSEN.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
ok = [k for k, v in m.items() if v.get("harvested")]
print(f"  ★ 採取成功 {len(ok)} / 機構別 {dict(collections.Counter(k[0] for k in ok))} / 設定別 {dict(collections.Counter(v.get('config') for v in m.values() if v.get('harvested')))}")
import numpy as np
L=[]; nt=0
for f in glob.glob("work/pool_t3_synth/*.npz"):
    z=np.load(f, allow_pickle=True); ls=[len(z[k]) for k in z.files if k.startswith("action_")]; L+=ls; nt+=1
L=np.array(L); print(f"  プール: {nt} タスク {len(L)} 本 / 長さ中央 {int(np.median(L)) if len(L) else 0} p90 {int(np.percentile(L,90)) if len(L) else 0} 最大 {L.max() if len(L) else 0}")
PY
say "SYNTH_HARVEST_DONE"
