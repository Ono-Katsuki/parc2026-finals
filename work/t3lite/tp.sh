#!/bin/zsh
# 11/14 降りる間に指を狭めておく(FXPRE)と、籠・トレイの壁を押さずに取り出せるか(本当の位置の先生、測定専用)。終わりの印 TP_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1 RIMC=1
T=LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding,LIVING_ROOM_SCENE1_pick_up_the_ketchup,LIVING_ROOM_SCENE2_pick_up_the_milk,LIVING_ROOM_SCENE2_pick_up_the_orange,LIVING_ROOM_SCENE3_pick_up_the_tomato,LIVING_ROOM_SCENE1_pick_up_the_alphabet,LIVING_ROOM_SCENE2_pick_up_the_tomato,LIVING_ROOM_SCENE3_pick_up_the_ketchup
P=(); for c in "0 .02" ".030 .02" ".034 .02" "0 0" ".030 0" ".034 0"; do a=(${=c}); FXPRE=$a[1] FXGDZ=$a[2] ./venv/bin/python $S/tyaw.py $T 0,1 $S/fxh/tp_$a[1]_$a[2].jsonl > $S/fxh/tp_$a[1]_$a[2].log 2>&1 < /dev/null & P+=($!); (( ${#P} % 3 == 0 )) && { for p in $P; do wait $p || true; done; P=() }; done
echo "$(date +%H:%M) TP_DONE"
