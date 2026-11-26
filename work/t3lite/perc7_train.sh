#!/bin/zsh
# ★ 11/12 公式の置き方の手本(o1 = 公式 init 10〜49)を足して補正器を学習し直す。特徴は追加分だけ抽出(射影は dino6 / near6 のものを借りる)→ 学習側で連結
#   near8 = near6 のデータ + o1、dref7 = dref6 のデータ + o1。物差し o(公式 3 課題 × init 0〜9)を見える規則(RULE4)で測る
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; ST=work/t3lite; D=$ST/refd; F=$HOME/dev/PARC2026_final/compe/t3/assets; L=work/t2eval/.mac_busy; setopt null_glob
[ -e $L ] && { echo "ロック中 $(cat $L)"; exit 1; }; echo "perc7_train $$" > $L
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
fail() { echo "$(date '+%H:%M') 停止: $1"; rm -f $L; exit 1; }
E=(SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1 RULE4=1 EVAL_EPS=10)
mkdir -p $ST/perc7ev
ev() {   # tag ref near
  local P=(); for k in 0 1 2; do env $E NEAR=$3 $PY $ST/mini4.py eval --ref $2 --head $ST/mini25/head_t2.pt --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $ST/ground_off4.json --shard $k/3 --out $ST/perc7ev/$1_$k.json > $ST/perc7ev/$1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  [ "$(cat $ST/perc7ev/$1_?.log | grep -c EVAL_DONE)" = 3 ] || fail "評価 $1"
  $PY - $1 <<'PYEOF'
import json, glob, sys, collections
R = [r for f in sorted(glob.glob(f"work/t3lite/perc7ev/{sys.argv[1]}_?.json")) for r in json.load(open(f))]; T = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in R: t = T[r["task"][9:24]]; t[0] += r["success"]; t[1] += 1; t[2] += r["lift"] > .05; t[3] += bool(r["collided"])
print(f"o[{sys.argv[1]}] 成功 {sum(r['success'] for r in R)}/{len(R)} | " + " ".join(f"{k} {v[0]}/{v[1]}(持ち上げ {v[2]} 衝突 {v[3]})" for k, v in sorted(T.items())), flush=True)
PYEOF
}
if [ ! -e $D/near_o1.npz ]; then $PY $ST/near_ref.py feats --data $D/o1 --out $D/near_o1.npz --frames 50000 --near .22 --pca-from $D/near6.npz > $D/near_o1_feats.log 2>&1 < /dev/null; grep -q NEAR_FEATS_DONE $D/near_o1_feats.log || fail "near 特徴"; fi
$PY $ST/near_ref.py train --feats $D/near6.npz,$D/near_o1.npz --out $D/near8.pt > $D/near8_train.log 2>&1 < /dev/null; grep -q NEAR_REF_DONE $D/near8_train.log || fail "near8 学習"
echo "$(date '+%H:%M') near8 $(grep -A3 '^周 25' $D/near8_train.log | tr '\n' ' ' | cut -c1-420)"
ev n8 $D/dref6.pt $D/near8.pt
if [ ! -e $D/dino_o1.npz ]; then $PY $ST/dino_feats.py --data $D/o1 --out $D/dino_o1.npz --frames 110000 --pca-from $D/dino6.npz > $D/dino_o1_feats.log 2>&1 < /dev/null; grep -q DINO_FEATS_DONE $D/dino_o1_feats.log || fail "dino 特徴"; fi
$PY $ST/refine_dino.py --feats $D/dino6.npz,$D/dino_o1.npz --out $D/dref7.pt --epochs 14 --drop .15 --abs > $D/dref7_train.log 2>&1 < /dev/null; grep -q REFINE_DINO_DONE $D/dref7_train.log || fail "dref7 学習"
echo "$(date '+%H:%M') dref7 $(grep -A3 '^周 14' $D/dref7_train.log | tr '\n' ' ' | cut -c1-600)"
ev d7n8 $D/dref7.pt $D/near8.pt
rm -f $L; echo PERC7_TRAIN_DONE
