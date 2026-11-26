#!/bin/zsh
# 11/02 ラメキンの手本の仕上げ(records/2026-10-30/r3x.md「ラメキンは解ける」): ramekin_teacher.py の行動列を collect_dpo.py の PARC_REPLAY で
#   採点と同じ条件(init 0・seed 42・10 step の基準・衝突 1mm・300 step)で再生し、本当に成功したものだけを画像つきの手本にする。
#   入力 work/ramekin_demo/replay_*.json → 再生の全部 work/ramekin_replay/out → 成功(非衝突・300 step 以内)だけ work/pool_ramekin_i0(collect_dpo の形)。並列 NP(既定 3)。
#   usage: zsh work/ramekin_replay.sh > work/logs/ramekin_replay.out 2>&1
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
NP=${NP:-3}; D=work/ramekin_demo; W=work/ramekin_replay; OUT=$W/out; OK=work/pool_ramekin_i0; mkdir -p $OUT $OK $W
python3 -I - $D $W <<'PY'
import json, glob, sys
d, w = sys.argv[1:3]
rows = {}
for f in sorted(glob.glob(d + "/replay_*.json")):
    rows.update(json.load(open(f)))
json.dump(rows, open(w + "/replay.json", "w"), ensure_ascii=False)
open(w + "/tasks.txt", "w").write("".join(k + "\n" for k in sorted(rows)))
print("行動列", len(rows), "課題")
PY
rm -f $W/shard_*.txt; awk -v n=$NP -v d=$W/shard_ '{ print > (d (NR-1) % n ".txt") }' $W/tasks.txt
for i in $(seq 0 $((NP - 1))); do
  [ -s $W/shard_$i.txt ] || continue
  env PARC_REPLAY=$W/replay.json PARC_EVAL=1 PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=$W/shard_$i.txt PARC_OUT=$OUT PARC_MODEL_ID=ramekin_teacher PARC_ROUND=40 \
      PARC_T1_TASKS_CSV=$W/t1csv_$i.csv PARC_REC_JOINT=1 \
      nice -n 5 ./venv/bin/python work/collect_dpo.py 1 $(grep -c . $W/shard_$i.txt) > work/logs/ramekin_replay_$i.log 2>&1 &
done
wait
./venv/bin/python -I - $OUT $OK <<'PY'
import glob, json, os, shutil, sys
import numpy as np
n = s = c = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
    for e in m.get("episodes", []):
        n += 1; c += bool(e.get("collided"))
        if e.get("success") and not e.get("collided") and 4 <= len(z["state_0"]) <= 300:
            s += 1; shutil.copy2(f, os.path.join(sys.argv[2], os.path.basename(f)))
print(f"再生の結果: {n} 本・成功(非衝突・300 step 以内){s} → {sys.argv[2]}・衝突 {c}")
PY
echo "$(date '+%m/%d %H:%M') RAMEKIN_REPLAY_DONE"
