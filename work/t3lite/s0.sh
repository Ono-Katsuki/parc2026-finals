#!/bin/zsh
# ★ 11/10 合成の状態(synth.py)を足した頭 head_s0 → u40(mini4、head_h0 4/80・ep0 2 と同じ条件)。指の食い違いも記録
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; R=work/t3lite/refd/dref5.pt; D=work/t3lite/mini22; J=work/t3lite/ground810_u40.json; H=${1:-head_s0}
until grep -q TRAIN_DONE $D/train_${H#head_}.log 2>/dev/null; do sleep 30; done
until [ "$(cat work/t3lite/mini21/rule4_?.log 2>/dev/null | grep -c EVAL_DONE)" = 3 ]; do sleep 30; done
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 RETRY=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR HELD_W RULE4
for k in 0 1 2; do XDUMP=$D/xd_$H caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/$H.pt --qwen-json $J --shard $k/3 --out $D/u40_${H}_$k.json > $D/u40_${H}_$k.log 2>&1 & done; wait
[ "$(cat $D/u40_${H}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_${H}_?.json'))),[]); print('頭 $H: 成功',sum(r['success'] for r in R),'/',len(R),'ep0',sum(r['success'] for r in R if r['ep']==0),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'規則だけ閉じる30step以上',sum(r['gmax']>=30 for r in R))"
grep -h "成功 True" $D/u40_${H}_?.log | cut -c1-80 || true
echo S0_DONE
