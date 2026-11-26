#!/bin/zsh
# 11/14 入れ子の椀: 提出の規則の縁つまみで高さだけ本当の縁の上にしたら解けるか(測定専用)。終わりの印 NESTH_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1 RIMC=1 NESTC=hi
P=()
for dz in .015 .010 .006; do RIM_DEPTH=$dz ./venv/bin/python $S/tyaw.py stack 0,1 $S/fxh/nesth_$dz.jsonl > $S/fxh/nesth_$dz.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
echo NESTH_DONE
