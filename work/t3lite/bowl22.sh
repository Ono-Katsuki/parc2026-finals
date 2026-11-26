#!/bin/zsh
# 11/13 gtrh の黒い椀 26 → 20 の切り分け: 頭(head_c2 / head_t2)× 補正器(dref8+near9b / dref6+near8)の残り 2 マスを 16 課題 × 2 で
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
SP=/tmp/scratchpad
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27; YN=$S/yawd/yaw1.pt
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "bowl22 $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
[ $(df -k ~ | tail -1 | awk '{print int($4/1048576)}') -ge 4 ] || die "空きが 4GB 未満"
A=(--list $D/bowl16.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground12_gtrh.json)
echo "$(date +%H:%M) 起動"
env NEAR=$S/refd/near8.pt DZCLIP=.35 YAWT=model YAWNET=$YN caffeinate -i $PY $S/mini4.py eval --ref $S/refd/dref6.pt --head $D/head_c2.pt $A --shard 0/1 --out $D/bw_c2old.json > $D/bw_c2old.log 2>&1 < /dev/null & P1=$!
env NEAR=$S/refd/near9b.pt DZCLIP=.35 YAWT=model YAWNET=$YN caffeinate -i $PY $S/mini4.py eval --ref $S/refd/dref8.pt --head $S/mini25/head_t2.pt $A --shard 0/1 --out $D/bw_t2new.json > $D/bw_t2new.log 2>&1 < /dev/null & P2=$!
wait $P1; wait $P2
[ "$(cat $D/bw_c2old.log $D/bw_t2new.log | grep -c EVAL_DONE)" = 2 ] || die "評価が完走せず"
./venv/bin/python - $D $SP <<'PYEOF'
import json, glob, sys
D, SP = sys.argv[1:3]
def L(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        s = open(f).read().strip()
        for r in (json.loads(s) if s.startswith("[") else [json.loads(l) for l in s.splitlines() if l.strip()]): out[(r["task"], r["ep"])] = r
    return out
X, Y = L(D + "/bw_c2old.json"), L(D + "/bw_t2new.json"); K = sorted(X)
C = {"head_c2 + 新補正器": L(D + "/c2_g_?.json"), "head_c2 + 旧補正器": X, "head_t2 + 新補正器": Y, "head_t2 + 旧補正器(基準)": L(SP + "/dz35_g_?.json")}
for n, A in C.items():
    print("黒い椀", n, sum(bool(A[k].get("success")) for k in K), "/", len(K), "衝突", sum(bool(A[k].get("collided")) for k in K), "300 切れ", sum(A[k]["steps"] >= 300 for k in K), "step 中央", sorted(A[k]["steps"] for k in K)[len(K) // 2], flush=True)
PYEOF
echo "$(date +%H:%M) BOWL22_DONE"; rm -f $L
