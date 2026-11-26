#!/bin/zsh
# ★ 11/12 仕切り箱の本: 手首を回した手本(refd/cad1)で近い補正器 near9 を作り、提出の形の上限(規則 + 本当の yaw)を測り直す。
# 引数: 札(例 a) 待つ印(cadcol.out の中の文字列) seed の頭(例 51 / 5 なら 51 と 52)
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; ST=work/t3lite; D=$ST/refd; L=work/t2eval/.mac_busy; setopt null_glob
SP=/tmp/scratchpad
TAG=${1:?札}; MK=${2:?印}; SD=${3:?seed}
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
fail() { echo "$(date '+%H:%M') 失敗: $1"; rm -f $L; exit 1 }
until grep -q "$MK" $ST/cadcol.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "cadnear $$" > $L ) 2>/dev/null; do sleep 37; done
[ "$(df -g ~ | tail -1 | awk '{print $4}')" -ge 4 ] || fail "ディスク不足"
V=$D/cad1_$TAG; rm -rf $V; $PY $ST/cad_view.py --src $D/cad1 --out $V --pat "_${SD}*.npz" > $D/cad_view_$TAG.log 2>&1; grep -q CAD_VIEW_DONE $D/cad_view_$TAG.log || fail "見出し"; echo "$(date '+%H:%M') 手本 $(tail -1 $D/cad_view_$TAG.log)(本が仕切りの中で始まったものだけ)"
$PY $ST/near_ref.py feats --data $V --out $D/near_cad$TAG.npz --frames 50000 --near .22 --pca-from $D/near6.npz > $D/near_cad${TAG}_feats.log 2>&1 < /dev/null; grep -q NEAR_FEATS_DONE $D/near_cad${TAG}_feats.log || fail "near 特徴"
echo "$(date '+%H:%M') $(grep NEAR_FEATS_DONE $D/near_cad${TAG}_feats.log)"
$PY $ST/near_ref.py train --feats $D/near6.npz,$D/near_o1.npz,$D/near_cad$TAG.npz --out $D/near9$TAG.pt > $D/near9${TAG}_train.log 2>&1 < /dev/null; grep -q NEAR_REF_DONE $D/near9${TAG}_train.log || fail "near9 学習"
echo "$(date '+%H:%M') near9$TAG $(grep -A3 '^周 25' $D/near9${TAG}_train.log | tr '\n' ' ' | cut -c1-520)"
$SP/cad_e.sh n9$TAG NEAR=$D/near9$TAG.pt RULE4=1 YAWT=true NROT=1 BOOKYC=90 CARRYH=.22
$PY - n9$TAG <<'PYEOF'
import json, glob, sys, collections, re
SP = "/tmp/scratchpad"
R = [r for f in sorted(glob.glob(f"{SP}/cad_{sys.argv[1]}_?.json")) for r in json.load(open(f))]; T = collections.defaultdict(lambda: [0, 0, 0])
for r in R: m = re.search(r"SCENE(\d+).*in_the_([a-z]+)_comp", r["task"]); t = T["".join(m.groups()) if m else r["task"][:20]]; t[0] += r["success"]; t[1] += 1; t[2] += r["lift"] > .03
print(f"キャディ[{sys.argv[1]}] 成功 {sum(r['success'] for r in R)}/{len(R)} 3cm 持ち上げ {sum(r['lift'] > .03 for r in R)} 衝突 {sum(bool(r['collided']) for r in R)} | " + " ".join(f"{k} {v[0]}/{v[1]}({v[2]})" for k, v in sorted(T.items())), flush=True)
PYEOF
rm -f $L; echo CADNEAR_DONE $TAG
