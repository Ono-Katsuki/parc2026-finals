#!/bin/zsh
# 11/13 観測ノイズ σ 0.001 をどの欄に掛けると崩れるかの切り分け(今の形: 頭 c2・dref8+near9b・フライパンの型)。u40 80 本 × {なし, grip, pos, quat}
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
SP=/tmp/scratchpad
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 EVAL_EPS=2 GOFST=.07
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "onk $$" > $L ) 2>/dev/null; do sleep 20; done
for c in ${@:-none grip pos quat}; do
  PE=(); for k in 0 1 2; do
    env ONOISE=$([ $c = none ] && echo 0 || echo .001) ONOISE_KEYS=$c ANOISE_SEED=$k FPNET=$S/yawd/fpn4.pt FPNET_YAW=1 FRYP=.15 NEAR=$S/refd/near9b.pt DZCLIP=0 YAWT=model FRYH=1 caffeinate -i $PY $S/mini4.py eval --ref $S/refd/dref8.pt --head $D/head_c2.pt --qwen-json $S/ground13_u40.json --shard $k/3 --out $SP/onk_${c}_$k.json > $SP/onk_${c}_$k.log 2>&1 < /dev/null & PE+=($!)
  done; for p in $PE; do wait $p; done
  echo "$(date +%H:%M) $c: $(grep -h EVAL_DONE $SP/onk_${c}_?.log | sed -e 's/EVAL_DONE 成功 //' -e 's/ 5cm以内 [0-9]*//' -e 's/持ち上げ3cm/持上/' | tr '\n' '|')"
done
rm -f $L; echo "$(date +%H:%M) ONK_DONE"
