#!/bin/zsh
# ★ 11/17 遠目の補正器を視点の摂動つきの画で学習し直す(dref9v)。根拠: ft20v で Qwen の点は掴む 0.9cm・置く 2.0cm(視点あり)なのに、視点だけの通しは 22/60・最接近 6.1cm・持ち上げ 36/60。補正器の直しを捨てると視点 +5・素 −8
#   収集(78 課題 × 6、視点の摂動 85%、先生の設定は cadfar.sh と同じ)→ 特徴(dino6 の射影)→ 学習(dref8 の材料 + 新しい分)→ 通し: 視点だけ・素(視点の網 + ft20v + dref9v)。出力 dview.out、印 DVIEW_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; PY=./venv/bin/python; ST=work/t3lite; D=$ST/refd; O=$D/v1; L=work/t2eval/.mac_busy; H=work/t3sub_h; I=work/t3sub_i
fail() { echo "$(date '+%H:%M') 失敗: $1"; exit 1 }
while ps -axo command | grep -q "[e]2eq_f20b.sh"; do sleep 30; done
until ( set -o noclobber; echo "dview $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
[ "$(df -g ~ | tail -1 | awk '{print $4}')" -ge 6 ] || fail "ディスク不足"
(
  export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
  export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 GOFS=1 WIDEW=.0396 MOVEOPEN=1 OPENDESC=1 STALLOPEN=1 CARRYH=.22 YAWC=1 BOOKYC=90 BOOKZ=.085 GOFSZ=.085 RC_VIEW=.85
  P=(); for k in 0 1 2; do caffeinate -i $PY $ST/refine_collect.py --out $O --eps 6 --seed 61 --miss .3 --shard $k/3 > $D/cv1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
)
[ "$(cat $D/cv1_?.log | grep -c COLLECT_DONE)" = 3 ] || fail "収集が完走せず"
echo "$(date '+%H:%M') v1 $(ls $O | wc -l | tr -d ' ') 本 成功 $(cat $D/cv1_?.log | grep -c '成功 True') / $(cat $D/cv1_?.log | grep -c '成功 ')"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
$PY $ST/dino_feats.py --data $O --out $D/dino_v1.npz --frames 60000 --pca-from $D/dino6.npz > $D/dino_v1_feats.log 2>&1 < /dev/null; grep -q DINO_FEATS_DONE $D/dino_v1_feats.log || fail "dino 特徴"
for t in a c; do [ -e $D/dino_cad$t.npz ] || { $PY $ST/dino_feats.py --data $D/cad1_$t --out $D/dino_cad$t.npz --frames 30000 --pca-from $D/dino6.npz > $D/dino_cad${t}_feats.log 2>&1 < /dev/null; grep -q DINO_FEATS_DONE $D/dino_cad${t}_feats.log || fail "dino 特徴 cad$t"; }; done   # 11/12 に消したキャッシュの作り直し(cadfar.sh と同じ)
$PY $ST/refine_dino.py --feats $D/dino6.npz,$D/dino_cada.npz,$D/dino_cadc.npz,$D/dino_v1.npz --out $D/dref9v.pt --epochs 14 --drop .15 --abs > $D/dref9v_train.log 2>&1 < /dev/null; grep -q REFINE_DINO_DONE $D/dref9v_train.log || fail "dref9v 学習"
echo "$(date '+%H:%M') dref9v $(grep -E '課題外|別init' $D/dref9v_train.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
rm -rf $I; mkdir -p $I/model_weights; cp work/t3sub_g/policy_server.py work/t3sub_g/requirements.txt $I/; for f in $PWD/$H/model_weights/*; do ln -s "$(readlink $f || echo $f)" $I/model_weights/$(basename $f); done
rm $I/model_weights/sense.pt; ln -s $PWD/$D/dref9v.pt $I/model_weights/sense.pt
run() { P=(); for k in 0 1; do XENV="$2" VIS_ONLY="$4" EXTRA="$5" $ST/e2eqx.sh $1_$k $I work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; }
run d9_v "T3_CAMNET=1" 8825 view "--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951"; run d9_r "T3_CAMNET=1" 8827 "" ""
echo "$(date +%H:%M) DVIEW_DONE"
