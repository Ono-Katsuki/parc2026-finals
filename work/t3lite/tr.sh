#!/bin/zsh
# 11/14 持ち上げたのに終わらない課題を追跡つきで直評価(測定専用)。usage: tr.sh <一覧> <名前> [env…]  終わりの印 TR_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; LST=$1; T=$2; shift 2
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1 HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 EVAL_EPS=2 GOFST=.07
export HLAT=.0015 FXDEB=999 YAWNET=$S/yawd/yaw1.pt YAWNET_MK=$S/yawd/yawmk1.pt FPNET=$S/yawd/fpn4.pt FPNET_YAW=1 FRYP=.15 NEAR=$S/refd/near9b.pt DZCLIP=0 YAWT=model FRYH=1
env "$@" ./venv/bin/python $S/mini4.py eval --ref $S/refd/dref8.pt --head $S/head_f3.pt --list $LST --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground13_gtrh.json --shard 0/1 --out $S/fxh/$T.json > $S/fxh/$T.log 2>&1 < /dev/null
echo "$(date +%H:%M) TR_DONE"
