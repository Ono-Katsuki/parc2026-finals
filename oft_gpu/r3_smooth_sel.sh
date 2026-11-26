#!/bin/bash
# ★ 10/31 暗記の手本を全部滑らかにする(項目 3「滑らかさ」。覚えた π は手本の滑らかさを写す → 手本を滑らかにすれば方策も滑らかになる)。記録 records/2026-10-30/r3x.md。
#   r3_smooth_named.sh の選び出し版: 元は 1 課題 1 本の選び出し(r3_select_demos.py の出力、symlink の置き場)。σ 2.5 → 1.5 → 1.0 の段々で、
#   どの σ でも再生に失敗した課題は元の手本のまま。再生(失敗も含む)は /work/r3sm に書き、採点の条件の成功(非衝突・300 step 未満)だけを r3gen/ppds<k>_i0 へ写す
#   (~/data の空きを失敗の再生で使わない)。最後に手先 jerk(r3_select_demos と同じ定義)を元の手本と対で出す。
#   usage: r3_smooth_sel.sh <選び出しの置き場(r3gen の下)> <最初の番号 k> [並列 8]   → ppds<k> / ppds<k+1> / ppds<k+2>
#   例: r3_smooth_sel.sh dgte_t1sel 8 8 ; r3_smooth_sel.sh dgte_t2sel 11 8
#   ★ 10/31 SM_SIGMAS で σ の段を替えられる(既定 "2.5 1.5 1.0")。平滑化済みの選び出しに重ねる 2 周目: SM_SIGMAS="3.0 2.0 1.0" r3_smooth_sel.sh dgte_t1sm 14 6
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
SRC=$1; K=$2; NP=${3:-8}; prev=""; names=""
COL=/work/kit/work/collect_dpo_r.py
# 再生は最新の collect_dpo(PARC_REPLAY・*_moved の init を含む)で。動いている収集の元ファイルは書き換えないので別名に写す
cmp -s /work/kit/work/collect_dpo.py "$COL" || cp /work/kit/work/collect_dpo.py "$COL"
grep -q newobj_have "$COL" && grep -q PARC_REPLAY "$COL" || { echo "★ $COL が古い(newobj_have / PARC_REPLAY が無い)→ 止める"; exit 1; }
for sg in ${SM_SIGMAS:-2.5 1.5 1.0}; do
  nm=ppds$K; K=$((K + 1))
  echo "$(date '+%m/%d %H:%M') σ=$sg → $nm(元 $SRC、済み ${prev:-なし})"
  $PY ~/r3x/r3_smooth.py $P $nm --src $SRC --sigma $sg ${prev:+--skip-dirs $prev} | tail -1
  if [ "$(grep -c . $P/$nm.txt)" -gt 0 ]; then
    TPL_OUT=/work/r3sm/${nm}_i0 nice -n 10 bash ~/r3x/r3_transplant.sh $nm $NP "$COL" | tail -2
    $PY - /work/r3sm/${nm}_i0 $P/r3gen/${nm}_i0 <<'PY'
import sys, glob, json, shutil, os
import numpy as np
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); n = k = 0
for f in sorted(glob.glob(src + "/*.npz")):
    try:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]; L = len(z["state_0"])
    except Exception:
        continue
    n += 1
    if e.get("success") and not e.get("collided") and 4 <= L < 300:
        shutil.copy2(f, os.path.join(dst, os.path.basename(f))); k += 1
print(f"  成功を写した: {k}/{n} → {dst}")
PY
  fi
  prev="$prev ${nm}_i0"; names="$names ${nm}_i0"
done
# 手先 jerk を元の手本と対で(課題ごとに、いちばん強く滑らかにできた版 = 番号の若い置き場)
$PY - "$P" "$SRC" $names <<'PY'
import sys, glob, json
from pathlib import Path
import numpy as np
P = Path(sys.argv[1]); src = sys.argv[2]; outs = sys.argv[3:]


def ej(st):
    st = np.asarray(st, np.float64)
    return float(np.linalg.norm(np.diff(st[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())


def jj(z):   # 関節 jerk(PARC_REC_JOINT=1 の joint_0 がある場合)
    if "joint_0" not in z.files:
        return float("nan")
    q = np.asarray(z["joint_0"], np.float64)
    return float(np.linalg.norm(np.diff(q[:, :7], 3, axis=0) / 0.05 ** 3, axis=1).mean()) if len(q) >= 4 else float("nan")


orig = {}
for f in glob.glob(str(P / "r3gen" / src / "*.npz")):
    try:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        orig[m["task_id"]] = (ej(z["state_0"]), jj(z), len(z["state_0"]))
    except Exception:
        pass
best = {}
for i, d in enumerate(outs):
    for f in glob.glob(str(P / "r3gen" / d / "*.npz")):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        except Exception:
            continue
        t = m["task_id"]
        if t in orig and t not in best:
            best[t] = (ej(z["state_0"]), jj(z), len(z["state_0"]), i)
ts = sorted(best)
if ts:
    a = np.array([orig[t][0] for t in ts]); b = np.array([best[t][0] for t in ts])
    qa = np.array([orig[t][1] for t in ts]); qb = np.array([best[t][1] for t in ts])
    la = np.array([orig[t][2] for t in ts]); lb = np.array([best[t][2] for t in ts])
    print(f"滑らかにできた課題 {len(ts)}/{len(orig)}(σ 別 {np.bincount([best[t][3] for t in ts], minlength=len(outs)).tolist()})")
    print(f"  手先 jerk 中央 {np.median(a):.2f} → {np.median(b):.2f}(比の中央 {np.median(b / a):.2f})")
    if np.isfinite(qa).any():
        print(f"  関節 jerk 中央 {np.nanmedian(qa):.2f} → {np.nanmedian(qb):.2f}(比の中央 {np.nanmedian(qb / qa):.2f})")
    print(f"  step 中央 {np.median(la):.0f} → {np.median(lb):.0f}")
PY
echo "$(date '+%m/%d %H:%M') SMOOTH_SEL_DONE $SRC"
