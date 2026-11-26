#!/bin/zsh
# ★ 11/21 先生の「降りながら閉じる」(CLDESC、mini_dagger.py)を本当の位置の先生で対に測る(測定専用・ロックは取らない = sim 1 本ぶん。重い測定とは重ねない)。
#   旗は 11/14 の先生の測定(tp.sh)と同じ一式。課題は work/t3lite/gtr_bddl の全部 × ep 0,1(init は work/t3_gtr_init_h = ホーム始まり)。
#   usage: cld1.sh <名前> [ENV…]   例 cld1.sh b0 / cld1.sh c1 CLDESC=.01   出力 fxh/cld_<名前>.jsonl・.log(途中から続く)  印 CLD_DONE <名前>
cd ~/dev/PARC2026_pre; S=work/t3lite; T=$1; shift
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 PLACE_HYS=1 PLACE_NEAR=.04 WIDE=1 MISSW=.002 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 WIDEW=.0396 CARRYG=1
export BDDL=$S/gtr_bddl INIT=work/t3_gtr_init_h TYPED=1 RIMC=1
env "$@" nice -n 10 ./venv/bin/python $S/tyaw.py KITCHEN,LIVING,STUDY 0,1 $S/fxh/cld_$T.jsonl >> $S/fxh/cld_$T.log 2>&1 < /dev/null
echo "$(date +%H:%M) CLD_DONE $T 本数 $(grep -c . $S/fxh/cld_$T.jsonl) 成功 $(grep -c '"ok": true' $S/fxh/cld_$T.jsonl) 完走 $(grep -c TYAW_DONE $S/fxh/cld_$T.log)"
