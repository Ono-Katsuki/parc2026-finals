#!/bin/zsh
# 11/14 mini4 直の評価(提出の形と同じ旗)。usage: m4.sh <頭> <u|g> <出力の名前> [Qwen の答えの json]   出力 work/t3lite/fxh/<名前>_?.json、終わりの印 M4_DONE
set -e; cd ~/dev/PARC2026_pre; S=work/t3lite; L=work/t2eval/.mac_busy; H=$1; W=$2; T=$3
until ( set -o noclobber; echo "m4z $$" > $L ) 2>/dev/null; do sleep 30; done; trap "rm -f $L" EXIT
case $W in
  u) A=(--qwen-json ${4:-$S/ground13_u40.json}); N=80;;
  g) A=(--list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json ${4:-$S/ground13_gtrh.json}); N=132;;
esac
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1 HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 EVAL_EPS=2 GOFST=.07
export HLAT=.0015 FXDEB=999 YAWNET=$S/yawd/yaw1.pt YAWNET_MK=$S/yawd/yawmk1.pt FPNET=$S/yawd/fpn4.pt FPNET_YAW=1 FRYP=.15 NEAR=$S/refd/near9b.pt DZCLIP=.35 FXDZHELD=1 YAWT=model FRYH=1
P=(); for k in 0 1 2; do caffeinate -i ./venv/bin/python $S/mini4.py eval --ref $S/refd/dref8.pt --head $H $A --shard $k/3 --out $S/fxh/${T}_$k.json > $S/fxh/${T}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
./venv/bin/python - $S/fxh/$T $N <<'PYEOF'
import json, glob, sys
X = [r for f in sorted(glob.glob(sys.argv[1] + "_?.json")) for r in json.load(open(f))]
print(sys.argv[1], "成功", sum(bool(r["success"]) for r in X), "/", len(X), "(期待", sys.argv[2], ") done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), flush=True)
PYEOF
echo "$(date '+%H:%M') M4_DONE"
