#!/bin/zsh
# 11/13 フライパン: 見た位置(Qwen + 補正器)の中心 + 本当の yaw で柄(15cm)を掴む(測定)。gtrw / gtrh / u40
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
SP=/tmp/scratchpad
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1 EVAL_EPS=2 GOFST=.07 TRACE4=20 TRACE_FCON=1
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "fry1 $$" > $L ) 2>/dev/null; do sleep 20; done
PE=()
for w in w h u; do
  case $w in w) A=(--list $SP/fry_g.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_w --qwen-json $S/ground13_gtrw.json);; h) A=(--list $SP/fry_g.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground13_gtrh.json);; u) A=(--list $SP/fry_u.txt --bddl work/t3_u55 --init-dir work/t3_u55_init --qwen-json $S/ground13_u40.json);; esac
  env NEAR=$S/refd/near9b.pt DZCLIP=0 YAWT=true FRYH=1 $PY $S/mini4.py eval --ref $S/refd/dref8.pt --head $D/head_c2.pt $A --shard 0/1 --out $SP/fry1_$w.json > $SP/fry1_$w.log 2>&1 < /dev/null & PE+=($!)
done
for p in $PE; do wait $p; done
for w in w h u; do echo "$w: $(grep -h EVAL_DONE $SP/fry1_$w.log | cut -c1-70)"; done
rm -f $L; echo "$(date +%H:%M) FRY1_DONE"
