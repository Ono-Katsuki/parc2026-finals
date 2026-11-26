#!/bin/zsh
# 学習外の物差し u951 の全課題で「何もしないで 300 step」→ 1mm 超動く物を並べる(測定専用)
cd ~/dev/PARC2026_pre
SC=/tmp/scratchpad
for k in 0 1; do
  for b in work/t3sub/g17_u40_$k/*.bddl; do
    T=${b:t:r}
    echo "== $k $T"
    PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python "$SC/still_probe.py" "$b" "work/t3_u55_init_h/$T.pruned_init" 1 2>&1 | grep "^#\|Error"
  done
done
echo STILL_ALL_DONE
