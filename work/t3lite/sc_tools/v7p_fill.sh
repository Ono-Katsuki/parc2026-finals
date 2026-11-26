#!/bin/zsh
# 11/21 空き切れで落ちた cld_v7p の 1 本(E_LIVING_ROOM_SCENE5 red mug left plate ep1)を同じ旗で取り直す(ep0,1 を別の jsonl に出し、ep0 が元と同じかを確かめてから ep1 だけ足す)
cd ~/dev/PARC2026_pre; S=work/t3lite; O=$1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1 RIMC=1
env OVP=.02 nice -n 10 ./venv/bin/python $S/tyaw.py E_LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate 0,1 $O > $O.log 2>&1 < /dev/null
echo "FILL_DONE $(grep -c . $O)"
