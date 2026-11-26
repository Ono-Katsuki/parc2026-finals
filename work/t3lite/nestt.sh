#!/bin/zsh
# 11/14 入れ子の椀(stack 系)を本当の位置の先生で: 種類の定数の縁(RIMC) と 本当の形の縁(RIM) を比べる(測定専用)。終わりの印 NESTT_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1
P=()
RIMC=1 ./venv/bin/python $S/tyaw.py stack 0,1 $S/fxh/nestt_rimc.jsonl > $S/fxh/nestt_rimc.log 2>&1 < /dev/null & P+=($!)
RIM=1 ./venv/bin/python $S/tyaw.py stack 0,1 $S/fxh/nestt_rim.jsonl > $S/fxh/nestt_rim.log 2>&1 < /dev/null & P+=($!)
RIM=1 RIM_DEPTH=.008 ./venv/bin/python $S/tyaw.py stack 0,1 $S/fxh/nestt_rim08.jsonl > $S/fxh/nestt_rim08.log 2>&1 < /dev/null & P+=($!)
for p in $P; do wait $p; done
echo NESTT_DONE
