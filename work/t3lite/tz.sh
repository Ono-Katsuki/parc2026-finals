#!/bin/zsh
# 11/14 籠・トレイから取り出す課題で、掴む高さを上げると「開いた指で降下中に容器を押す」が消えるか(本当の位置の先生、測定専用)。終わりの印 TZ_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1 RIMC=1
P=(); for z in 0 .006 .012 .02; do OFF="0,0,$z" ./venv/bin/python $S/tyaw.py LIVING_ROOM_SCENE1,LIVING_ROOM_SCENE2,LIVING_ROOM_SCENE3,LIVING_ROOM_SCENE4 0,1 $S/fxh/tz_$z.jsonl > $S/fxh/tz_$z.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p || true; done
echo "$(date +%H:%M) TZ_DONE"
