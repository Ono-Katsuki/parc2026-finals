#!/bin/zsh
# 10/19 R3 の合成の組み合わせ(work/t3_combo、gen_t3_combo.py)の初期状態: 単独 S・2 物体 M を 12 本ずつ(種 0、物差し u55 は種 961)。
#   対 O は親 M の init を共有(symlink)= 同じ状態で指示だけ違う対
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
TASKS=$(python3 -I -c "
import json;m=json.load(open('work/t3_combo/BENCH.json'))
print(','.join(k for k,v in m.items() if v['combo']['type'] in ('S','M')))")
venv/bin/python work/make_init_synth.py --bddl-dir work/t3_combo --base-dir work/t3_combo_base --base-fallback work/t3_combo_base \
  --human work/pool_human_l90l10 --out work/t3_combo_init --n 12 --tries 250 --seed 0 --force-holder-anchor --place-from-bench --spread 0.05 \
  --tasks "$TASKS" > work/logs/combo_init.log 2>&1
python3 -I - <<'PY'
import json, os
from pathlib import Path
m = json.load(open('work/t3_combo/BENCH.json')); d = Path('work/t3_combo_init'); n = 0
for k, v in m.items():
    if v['combo']['type'] == 'O':
        src = d / f"{v['combo']['parent']}.pruned_init"; dst = d / f"{k}.pruned_init"
        if src.exists() and not dst.exists():
            dst.symlink_to(src.name); n += 1
print('対の init を共有', n)
PY
echo "$(date '+%m/%d %H:%M') COMBO_INIT_DONE $(ls work/t3_combo_init/*.pruned_init | wc -l | tr -d ' ') / 52"
