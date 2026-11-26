#!/bin/zsh
# 11/13 向きを広く振った(JYAW=π)ホーム始まりの物差し gtrw: 公式の init(直立 + yaw 乱数)に寄せる。init → Qwen(t3sub_x)→ 頭 c2 の基準 → 新しい型(モカの向きの網 + 瓶の掴む点)
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
SP=/tmp/scratchpad
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27; YN=$S/yawd/yaw1.pt
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 EVAL_EPS=2
W=work/t3_gtr_init_w
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "gtrw $$" > $L ) 2>/dev/null; do sleep 20; done
PD=(); for k in 0 1 2; do env JYAW=3.1416 SHARD=$k/3 $PY $S/dump_gtr_init.py $W 900011,900012 > $S/gtrw_dump_$k.log 2>&1 < /dev/null & PD+=($!); done; for p in $PD; do wait $p; done
n=$(ls $W | wc -l | tr -d ' '); echo "$(date +%H:%M) init $n 課題"; if [ $n -lt 60 ]; then echo "GTRW_FAIL init"; rm -f $L; exit 1; fi
env LIST=work/evalcfg/t3_gtrh.txt BDDL=$S/gtr_bddl INIT=$W SUB=work/t3sub_x $PY $S/qwen_gtr.py $S/ground13_gtrw.json > $S/ground13_gtrw.log 2>&1 < /dev/null
tail -1 $S/ground13_gtrw.log; if ! grep -q QWEN_GTR_DONE $S/ground13_gtrw.log; then echo "GTRW_FAIL qwen"; rm -f $L; exit 1; fi
ev() {  # $1 = 出力の頭, 残り = env
  PE=(); for k in 0 1 2; do env NEAR=$S/refd/near9b.pt DZCLIP=0 YAWT=model YAWNET=$YN "${@:2}" $PY $S/mini4.py eval --ref $S/refd/dref8.pt --head $D/head_c2.pt --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir $W --qwen-json $S/ground13_gtrw.json --shard $k/3 --out $D/${1}_$k.json > $D/${1}_$k.log 2>&1 < /dev/null & PE+=($!); done; for p in $PE; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -h EVAL_DONE $D/${1}_?.log | cut -c1-60 | tr '\n' ' ')"
}
ev w13_g X=0
ev w13n_g GOFST=.07 YAWNET_MK=$S/yawd/yawmk1.pt
rm -f $L; echo "$(date +%H:%M) GTRW_DONE"
