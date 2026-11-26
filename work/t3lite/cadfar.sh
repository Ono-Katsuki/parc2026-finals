#!/bin/zsh
# ★ 11/12 仕切り箱の本その 2: 追跡(cad_tr)で 手前の仕切りは水平が 5cm 外れたまま(遠い補正器 dref6 は仕切り箱を見たことが無い・近い補正器は外れた位置の画面が少ない)。
#   1) わざと外す試行を半分にした手本 seed 53(--miss .5)  2) 近い補正器 near9b(near9a の特徴 + seed 53)  3) 遠い補正器 dref8(dino6 + 仕切り箱)  4) 物差し 80 本を near9b / near9b+dref8 で。
#   出力 work/t3lite/cadfar.out、印 CADFAR_DONE。ロック待ち(重い仕事は直列)。
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; PY=./venv/bin/python; ST=work/t3lite; D=$ST/refd; O=$D/cad1; L=work/t2eval/.mac_busy
SP=/tmp/scratchpad
fail() { echo "$(date '+%H:%M') 失敗: $1"; rm -f $L; exit 1 }
disk() { [ "$(df -g ~ | tail -1 | awk '{print $4}')" -ge ${1:-4} ] || fail "ディスク不足($2)" }
until grep -q "TRIMX_DONE" $SP/trimx.out 2>/dev/null; do sleep 29; done   # ★ 14:30 先生の縁つまみの測り直し(軽い sim 3 本・8 分)を先に通す
until ( set -o noclobber; echo "cadfar $$" > $L ) 2>/dev/null; do sleep 31; done
for i in $(seq 60); do [ "$(df -g ~ | tail -1 | awk '{print $4}')" -ge 5 ] && break; sleep 30; done   # ★ 14:30 swap が 14GB に膨らみ空きが 2.5GB まで減った。前の走が終わって swap が縮むのを 30 分まで待つ
disk 5 収集
if [ "$(ls $O | grep -c '_53[0-9]*\.npz')" -lt 300 ]; then (
  export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
  export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 GOFS=1 WIDEW=.0396 MOVEOPEN=1 OPENDESC=1 STALLOPEN=1 CARRYH=.22 YAWC=1 BOOKYC=90 BOOKZ=.085 GOFSZ=.085
  P=(); for k in 0 1 2; do caffeinate -i $PY $ST/refine_collect.py --tasks $ST/cad_bddl --init-dir work/t3_gtr_init_c2 --out $O --eps 40 --seed 53 --miss .5 --shard $k/3 > $D/ccad_53_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
); fi
[ "$(cat $D/ccad_53_?.log | grep -c COLLECT_DONE)" = 3 ] || fail "収集が完走せず"
echo "$(date '+%H:%M') cad1 seed 53 $(ls $O | wc -l | tr -d ' ') 本 成功 $(cat $D/ccad_53_?.log | grep -c '成功 True') / $(cat $D/ccad_53_?.log | grep -c '成功 ')"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
V=$D/cad1_c; rm -rf $V; $PY $ST/cad_view.py --src $O --out $V --pat "_53*.npz" > $D/cad_view_c.log 2>&1; grep -q CAD_VIEW_DONE $D/cad_view_c.log || fail "見出し"; echo "$(date '+%H:%M') 手本 $(tail -1 $D/cad_view_c.log)"
disk 4 near
$PY $ST/near_ref.py feats --data $V --out $D/near_cadc.npz --frames 30000 --near .22 --pca-from $D/near6.npz > $D/near_cadc_feats.log 2>&1 < /dev/null; grep -q NEAR_FEATS_DONE $D/near_cadc_feats.log || fail "near 特徴"
echo "$(date '+%H:%M') $(grep NEAR_FEATS_DONE $D/near_cadc_feats.log)"
$PY $ST/near_ref.py train --feats $D/near6.npz,$D/near_o1.npz,$D/near_cada.npz,$D/near_cadc.npz --out $D/near9b.pt > $D/near9b_train.log 2>&1 < /dev/null; grep -q NEAR_REF_DONE $D/near9b_train.log || fail "near9b 学習"
echo "$(date '+%H:%M') near9b $(grep -A3 '^周 25' $D/near9b_train.log | tr '\n' ' ' | cut -c1-420)"
disk 4 dino
for t in a c; do [ -e $D/dino_cad$t.npz ] || { $PY $ST/dino_feats.py --data $D/cad1_$t --out $D/dino_cad$t.npz --frames 30000 --pca-from $D/dino6.npz > $D/dino_cad${t}_feats.log 2>&1 < /dev/null; grep -q DINO_FEATS_DONE $D/dino_cad${t}_feats.log || fail "dino 特徴 $t"; }; done
echo "$(date '+%H:%M') 遠い特徴 $(ls -la $D/dino_cad?.npz | awk '{printf "%.1fGB ", $5/1e9}')"
$PY $ST/refine_dino.py --feats $D/dino6.npz,$D/dino_cada.npz,$D/dino_cadc.npz --out $D/dref8.pt --epochs 14 --drop .15 --abs > $D/dref8_train.log 2>&1 < /dev/null; grep -q REFINE_DINO_DONE $D/dref8_train.log || fail "dref8 学習"
echo "$(date '+%H:%M') dref8 $(grep -E '課題外|別init' $D/dref8_train.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
$SP/cad_e.sh n9b NEAR=$D/near9b.pt RULE4=1 YAWT=true NROT=1 BOOKYC=90 CARRYH=.22
env REFO=$D/dref8.pt $SP/cad_e.sh n9bd8 NEAR=$D/near9b.pt RULE4=1 YAWT=true NROT=1 BOOKYC=90 CARRYH=.22
./venv/bin/python - <<'PYEOF'
import json, glob, collections, re
SP = "/tmp/scratchpad"
for tag in ("n9a", "n9b", "n9bd8"):
    R = [r for f in sorted(glob.glob(f"{SP}/cad_{tag}_?.json")) for r in json.load(open(f))]; T = collections.defaultdict(lambda: [0, 0, 0])
    for r in R: m = re.search(r"SCENE(\d+).*in_the_([a-z]+)_comp", r["task"]); t = T["".join(m.groups()) if m else r["task"][:20]]; t[0] += r["success"]; t[1] += 1; t[2] += r["lift"] > .03
    print(f"キャディ[{tag}] 成功 {sum(r['success'] for r in R)}/{len(R)} 3cm 持ち上げ {sum(r['lift'] > .03 for r in R)} 衝突 {sum(bool(r['collided']) for r in R)} | " + " ".join(f"{k} {v[0]}/{v[1]}({v[2]})" for k, v in sorted(T.items())), flush=True)
PYEOF
rm -f $L; echo "$(date '+%H:%M') CADFAR_DONE"
