#!/bin/bash
# ★ 11/20 16:30 pq11go.sh の差し替え(親だけ pid で止めた後に起動。走っている kzp c951/u951 の塊はそのまま終わらせる)
# ユーザー 11/20→ ここから先の通しは軌跡つき(pq2t.sh → podrun3t.sh が PARC_T3_TRAJ を付ける)にして、採点の滑らかさ 9 項目を毎回出せるようにする。
# kzp が終わったら khz と成功の合計(c951 + u951)を比べ、多い方(同数なら部品の少ない khz)を候補 W にして、
#   (1) W の摂動なし ucl・ccl(壊れていないかだけ) (2) W の全重ね c951・u951 をもう一度(成功は元と一致するはず = 滑らかさの対の基準)
cd /root/sim || exit 1
until grep -q "PQ_DONE kzp" pq_kzp.out 2>/dev/null; do sleep 30; done
W=$(/root/simenv/bin/python - <<'PY'
import json, glob
def tot(n):
    s = 0
    for c in ("c951", "u951"):
        fs = sorted(glob.glob(f"/root/sim/out/{n}_{c}_?.json")); assert len(fs) == 2, (n, c, fs)
        for f in fs:
            R = json.load(open(f)); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R)); s += sum(bool(r["done"] and not r["collided"]) for r in R)
    return s
a, b = tot("khz"), tot("kzp"); print("kzp" if b > a else "khz")
PY
)
[ "$W" = khz ] || [ "$W" = kzp ] || { echo "★ 候補が決まらず停止: $W" > pq12_done; exit 1; }
echo "$(date +%H:%M) 候補 $W" > pq12_w
bash pq2t.sh ${W}t work/t3sub_s6q_ft23b_$W 9580 ucl ccl > pq_${W}t.out 2>&1
bash pq2t.sh ${W}t work/t3sub_s6q_ft23b_$W 9580 c951 u951 >> pq_${W}t.out 2>&1
echo PQ12_DONE > pq12_done
