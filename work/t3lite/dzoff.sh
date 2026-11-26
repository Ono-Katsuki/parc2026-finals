#!/bin/zsh
# 11/13 LB で下向きの速さの上限(DZCLIP .35)を入れた版が done 0/8(前 2 回は 2/8)→ head_c2 + 新しい知覚で上限を外したときの u40・gtrh・仕切り箱を測り、上限あり(c2_*)と対で比べる
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27; YN=$S/yawd/yaw1.pt
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$S/refd/near9b.pt WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "dzoff $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
ev() {   # $1 = 物差し(c u g)
  [ $(df -k ~ | tail -1 | awk '{print int($4/1048576)}') -ge 4 ] || die "空きが 4GB 未満"
  local A=() E=2
  case $1 in
    c) A=(--list work/evalcfg/t3_cad.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_c --qwen-json $S/ground12_cad.json); E=8;;
    u) A=(--qwen-json $S/ground12_u40.json);;
    g) A=(--list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground12_gtrh.json);;
  esac
  local P=(); for k in 0 1 2; do env EVAL_EPS=$E YAWT=model YAWNET=$YN caffeinate -i $PY $S/mini4.py eval --ref $S/refd/dref8.pt --head $D/head_c2.pt $A --shard $k/3 --out $D/c2z_$1_$k.json > $D/c2z_$1_$k.log 2>&1 < /dev/null & P+=($!); done
  for p in $P; do wait $p; done
  [ "$(cat $D/c2z_$1_?.log | grep -c EVAL_DONE)" = 3 ] || die "評価が完走せず $1"
  ./venv/bin/python - $D $1 <<'PYEOF'
import json, glob, sys, statistics as st
D, w = sys.argv[1:3]
def L(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        s = open(f).read().strip()
        for r in (json.loads(s) if s.startswith("[") else [json.loads(l) for l in s.splitlines() if l.strip()]): out[(r["task"], r["ep"])] = r
    return out
ok = lambda r: bool(r.get("success")); rb = lambda r: ok(r) and not any(v > 0.001 for v in (r.get("sup_moved") or {}).values())
A, B = L("%s/c2z_%s_?.json" % (D, w)), L("%s/c2_%s_?.json" % (D, w)); K = [k for k in sorted(A) if k in B]
for n, X in (("上限なし", A), ("上限 .35", B)):
    s = [X[k]["steps"] for k in K if ok(X[k])]
    print({"u": "u40", "g": "gtrh", "c": "仕切り箱"}[w], n, "成功", sum(ok(X[k]) for k in K), "/", len(K), "done", sum(bool(X[k].get("done")) for k in K), "衝突", sum(bool(X[k].get("collided")) for k in K), "支えも動かさない", sum(rb(X[k]) for k in K), "成功の step 中央", st.median(s) if s else "-", flush=True)
print("   上限なしだけ成功", sum(ok(A[k]) and not ok(B[k]) for k in K), "上限 .35 だけ成功", sum(ok(B[k]) and not ok(A[k]) for k in K), "| 黒い椀", sum(ok(A[k]) for k in K if "black_bowl" in k[0]), "対", sum(ok(B[k]) for k in K if "black_bowl" in k[0]), flush=True)
PYEOF
}
echo "$(date +%H:%M) 起動"
for w in u g c; do ev $w; echo "$(date +%H:%M) $w 済み"; done
echo "$(date +%H:%M) DZOFF_DONE"; rm -f $L
