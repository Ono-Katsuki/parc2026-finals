#!/bin/zsh
# ★ 11/14 qft18r: 聞き直し専用の 4 本目の Qwen。ft13k から、聞き直す時点の画面(gt_req: 公式 2 マグ init 10〜49・LR5 の 2 マグ・KS8 のモカ 2 つ・LR6 のマグとプリン。答え = まだ領域に入っていない最初の目標の物の今の位置と置き場)を 3 重ね
#   + 忘れ止め(途中の画面で掴んでいないもの gt_mid_ng・gt_cover・gt_off から 400)で 2 周 → 焼いて work/t3sub_g/model_weights/qwen_req → 評価用の画面(gt_req_ho: 公式 2 マグ init 0〜9)で測る。出力 work/t3lite/qft18.out、終わりの印 QFT18_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; X=work/t3sub_g
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "qft18 $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
[ $(free) -ge 6 ] || die "空きが 6GB 未満"
n=$(ls $S/gt_req | wc -l | tr -d ' '); [ $n -ge 150 ] || die "gt_req が $n 枚"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
if ! grep -q FT_DONE $S/ft18r_q08.log 2>/dev/null; then
  caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft18r_q08 --epochs 2 --lr 1e-4 --resume $S/ft13k_q08 --data $S/gt_req,$S/gt_req/,$S/gt_req// --replay $S/gt_mid_ng,$S/gt_cover,$S/gt_off --replay-n 400 > $S/ft18r_q08.log 2>&1 < /dev/null
  grep -q FT_DONE $S/ft18r_q08.log || die "学習 ft18r"
fi
echo "$(date +%H:%M) ft18r: gt_req $n 枚 $(grep '学習の例' $S/ft18r_q08.log | cut -c1-120) $(grep 'step' $S/ft18r_q08.log | tail -1 | cut -c1-80)"
[ $(free) -ge 4 ] || die "空きが 4GB 未満(焼き込み前)"
$PY $S/bake_q.py $S/ft18r_q08 $X/model_weights/qwen_req 2>&1 | grep BAKE_DONE || die "焼き込み"
MODEL=qwen_req MODELP=qwen_req $PY $S/qreq.py $S/gt_req_ho 2>&1 | grep -a "ep[0-9]\|QREQ" | cut -c1-200
rm -f $L; echo "$(date +%H:%M) QFT18_DONE"
