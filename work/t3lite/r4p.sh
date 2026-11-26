#!/bin/zsh
# ★ 11/10 夜 頭の経路(mini4)の規則を、見える情報だけで最良の規則(mini3 x1 = 12/80・持ち上げ 27)に揃える測定。RULE4 = 頭が写す規則そのもので動かす
#   元: rule4 6/80・持ち上げ 19(NEAR・WIDE・MISSW・PLACE_CLIP・マグ縁 なし、縁は手先の向きの壁)
#   q1 = + NEAR near5・WIDE・MISSW .002・PLACE_CLIP .005 / q2 = q1 + RVIS2(名前で決まる縁の半径・高さ、マグも)+ RIMV_AX(指の向きに沿った壁)
#   ★ 22:05 Qwen の答えは ft11(ground11_u40e: 置く 0.2cm・掴む 1.4cm)に替えた。比べる相手は mini3 の rule_ground11
#   ph3(プールの順方向の手本)は外した: ラベルは変換時の規則の答えなので、規則を直す前に作ると作り直しになる
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; T=work/t3lite; R=$T/refd/dref5.pt; D=$T/mini23; J=${J:-$T/ground11_u40e.json}; mkdir -p $D
until grep -q FT11_DONE $T/ft11c.out 2>/dev/null || ! pgrep -f "zsh work/t3lite/ft11c.sh" > /dev/null; do sleep 30; done
grep -q FT11_DONE $T/ft11c.out || echo "★ ft11c は FT11_DONE なしで終わった(続行)"
echo "r4p" > work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 RULE4=1
export NEAR=$T/refd/near5.pt WIDE=1 MISSW=.002 PLACE_CLIP=.005
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY
tags=($@); [ $#tags = 0 ] && tags=(q2 q1 q2e)   # zsh は既定値の文字列を単語に分けない → 配列で
for tag in $tags; do
  unset RVIS2 RIMV_AX AEMA
  [ $tag = q2e ] && export RVIS2=1 RIMV_AX=1 AEMA=.5   # q2 + 並進行動の指数平均(jerk の項)
  [ $tag = q2 ] && export RVIS2=1 RIMV_AX=1
  [ $tag = q3 ] && export RVIS2=1
  for k in 0 1 2; do caffeinate -i $PY $T/mini4.py eval --ref $R --head $T/mini22/head_s0.pt --qwen-json $J --shard $k/3 --out $D/r4_${tag}_$k.json > $D/r4_${tag}_$k.log 2>&1 & done; wait
  [ "$(cat $D/r4_${tag}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $tag"; rm -f work/t2eval/.mac_busy; exit 1; }
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/r4_${tag}_?.json'))),[]); print('規則(頭の経路) $tag: 成功',sum(r['success'] for r in R),'/',len(R),'ep0',sum(r['success'] for r in R if r['ep']==0),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R)); S=[r for r in R if r['success']]; S and print('   成功本の中央: step',sorted(r['steps'] for r in S)[len(S)//2],'jerk',sorted(r.get('jerk',0) for r in S)[len(S)//2],'経路',sorted(r.get('path',0) for r in S)[len(S)//2]); [print('   ',r['task'][:70],'ep',r['ep']) for r in R if r['success']]"
done
rm -f work/t2eval/.mac_busy; echo R4P_DONE
