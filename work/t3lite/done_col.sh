#!/bin/zsh
# ★ 11/19 「終わり」の出力の手本の収集(頭 f3 で動かす・見当は本当の位置・聞き直しは REQ2 = データ生成専用)。成功の後も 40 step 続け、コマごとの本当の状態を残す。
# usage: done_col.sh <名前> <bddl の置き場> <init の置き場> <一覧> <分割 k/n> [ENV…]  出力 fxh/<名前>.log・done_d/<名前>/  印 COL_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; T=$1; BD=$2; ID=$3; LST=$4; SH=$5; shift 5
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1 HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 GOFST=.07
export HLAT=.0015 FXDEB=999 YAWNET=work/t3sub_g/model_weights/yaw.pt YAWNET_MK=work/t3sub_g/model_weights/yawmk.pt FPNET=work/t3sub_g/model_weights/fpn.pt FPNET_YAW=1 FRYP=.15 NEAR=work/t3sub_g/model_weights/near.pt DZCLIP=0 YAWT=model FRYH=1
export FXOPN=1 REQ2=1 REQTRUE0=1 DONE_EXTRA=40 XDUMP=$S/done_d/$T
env "$@" ./venv/bin/python $S/mini4.py eval --ref $S/refd/dref9v.pt --head $S/head_f3.pt --list $LST --bddl $BD --init-dir $ID --qwen-json $S/ground13_off.json --shard $SH --out $S/fxh/$T.json > $S/fxh/$T.log 2>&1 < /dev/null
echo "$(date +%H:%M) COL_DONE $T"
