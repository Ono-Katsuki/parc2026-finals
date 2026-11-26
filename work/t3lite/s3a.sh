#!/bin/zsh
# ★ 11/11 昼 先生 v5(MOVEOPEN OPENDESC CARRYH .13 STALLOPEN、本当の位置 82 本で 58 → 69・失い 0)で既存の手本を全部付け直し、頭 t0 を学習する。
#   シムは回さない(付け直しは CPU 1 本、学習は MPS)。補正器の採否(s2c)を待たずに進められる部分だけ。続きは s3b.sh(DAgger、ホーム始まり・新しい補正器)。
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; S=work/t3lite; D=$S/mini25; mkdir -p $D
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4 AEMA
[ $(free) -ge 6 ] || { echo "空きが 6GB 未満 → 停止"; exit 1; }
SRC=$S/mini7/r0,$S/mini7/r1,$S/mini7/r2,$S/mini7/r3,$S/mini7/r4,$S/mini7/r5,$S/mini11/r6,$S/mini11/r7,$S/mini12/r8,$S/mini12/r9,$S/mini13/r10,$S/mini13/r11,$S/mini14/r0,$S/mini14/r1
$PY $S/relabel.py --data $SRC --out $D/rl 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini16/u0 --out $D/rlu --bddl work/t3_u55 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini17/ph,$S/mini17/ph2 --out $D/rlp 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini24/r1,$S/mini24/r2 --out $D/rl2 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini24/u1,$S/mini24/u2 --out $D/rlu2 --bddl work/t3_u55 2>&1 | tail -1
echo "$(date '+%H:%M') 付け直し gtr $(ls $D/rl | wc -l) u55 $(ls $D/rlu | wc -l) プール $(ls $D/rlp | wc -l) DAgger gtr $(ls $D/rl2 | wc -l) u55 $(ls $D/rlu2 | wc -l) (空き $(free)GB)"
[ "$(ls $D/rl | wc -l)" -ge 7000 ] && [ "$(ls $D/rlp | wc -l)" -ge 18000 ] && [ "$(ls $D/rl2 | wc -l)" -ge 1100 ] && [ "$(ls $D/rlu2 | wc -l)" -ge 600 ] || { echo "付け直しの本数が足りない → 停止"; exit 1; }
$PY $S/mini3.py train --data $D/rl,$D/rlu,$D/rlp,$D/rl2,$D/rlu2 --head $D/head_t0.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'
[ -f $D/head_t0.pt ] || { echo "頭が出来ず停止"; exit 1; }
echo S3A_DONE
