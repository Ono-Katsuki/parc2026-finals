#!/bin/zsh
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; echo "refine_more $$" > $L; D=work/t3lite/refd
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for s in 2 3; do for k in 0 1 2 3 4 5; do caffeinate -i ./venv/bin/python work/t3lite/refine_collect.py --out $D/s$s --eps 6 --seed $s --shard $k/6 > $D/c${s}_$k.log 2>&1 & done; wait; done
du -sh $D/s*; caffeinate -i ./venv/bin/python work/t3lite/refine_train.py --data $D/s1,$D/s2,$D/s3 --out $D/ref2.pt --epochs 14 > $D/train2.log 2>&1
rm -f $L; echo REFINE_MORE_DONE
