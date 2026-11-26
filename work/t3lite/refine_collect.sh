#!/bin/zsh
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; echo "refine_collect $$" > $L; D=work/t3lite/refd; mkdir -p $D
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for k in 0 1 2 3 4 5; do caffeinate -i ./venv/bin/python work/t3lite/refine_collect.py --out $D/s1 --eps 6 --seed 1 --shard $k/6 > $D/c_$k.log 2>&1 & done; wait
grep -h COLLECT_DONE $D/c_*.log; du -sh $D/s1; rm -f $L; echo REFINE_COLLECT_DONE
