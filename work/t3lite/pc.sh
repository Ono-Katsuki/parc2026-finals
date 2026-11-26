#!/bin/zsh
# ★ 11/10 置き場所を Qwen の見当 ±5mm に留める(PLACE_CLIP=.005、規則で 8→12/80)を頭の経路(mini4)でも測る
#   usage: pc.sh <頭の .pt> <待つ印のファイル> <待つ印>   例: pc.sh work/t3lite/mini20/head_h0.pt work/t3lite/place_y.out PLACEY_DONE
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; R=work/t3lite/refd/dref5.pt; D=work/t3lite/mini22; J=work/t3lite/ground810_u40.json; HP=$1; H=${${1:t}:r}
until grep -q "$3" $2 2>/dev/null; do sleep 30; done
[ -f $HP ] || { echo "頭が無い $H"; exit 1; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 RETRY=1 PLACE_CLIP=.005
unset BOW BOW_ZERO RIM RIM_SIDE NEAR HELD_W RULE4
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $HP --qwen-json $J --shard $k/3 --out $D/u40pc_${H}_$k.json > $D/u40pc_${H}_$k.log 2>&1 & done; wait
[ "$(cat $D/u40pc_${H}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40pc_${H}_?.json'))),[]); print('頭 $H + 置き場所を留める: 成功',sum(r['success'] for r in R),'/',len(R),'ep0',sum(r['success'] for r in R if r['ep']==0),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R))"
grep -h "成功 True" $D/u40pc_${H}_?.log | cut -c1-80 || true
echo PC_DONE $H
