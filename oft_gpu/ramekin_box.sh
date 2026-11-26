#!/bin/bash
# ★ 11/02 ラメキンの手本を box の描画で作る(records/2026-10-30/r3x.md「ラメキンは解ける」)。
#   Mac の ramekin_teacher.py が作った行動列(HF katsukiono/parc2026-box の t12pools/ramekin_demo、256 課題)を取り、
#   r3_transplant.sh(collect_dpo の PARC_REPLAY = 採点と同じ条件)で再生 → 成功(非衝突・300 step 以内)だけ r3gen/ramekin_i0 へ。
#   Mac の描画は照明の変種の一部を真っ黒に描く(34 中 12 本。box は 0)ので、画像は box で撮り直す。
#   ★ 11/02 汎用: ramekin_box.sh [HF のパス 既定 t12pools/ramekin_demo] [名前 既定 ramekin](椀の作り手 bowl_teacher.py の T2 の穴も同じ流れ)
#   usage: setsid nohup bash ~/r3x/ramekin_box.sh [t12pools/<行動列>] [<名前>] >> ~/data/parc/ramekin_box.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; NP=${NP:-4}; SRC=${1:-t12pools/ramekin_demo}; NM=${2:-ramekin}
say() { echo "$(date '+%m/%d %H:%M') ramekin_box[$NM]: $*"; }
say "行動列を取る"
"$PY" /work/kit/work/hf_pool_fetch.py "$SRC" "$P/${NM}_actions" || { say "★ 取れない"; exit 1; }
"$PY" - "$P" "$NM" <<'PY'
import glob, json, sys
import numpy as np
P, NM = sys.argv[1:3]; rows = {}
for f in sorted(glob.glob(P + f"/{NM}_actions/*.npz")):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    rows[m["task_id"]] = [f, 0]
json.dump(rows, open(P + f"/{NM}.json", "w"), ensure_ascii=False)
open(P + f"/{NM}.txt", "w").write("".join(k + "\n" for k in sorted(rows)))
print("  再生する課題", len(rows))
PY
[ -f /work/kit/work/collect_dpo_r.py ] || cp /work/kit/work/collect_dpo.py /work/kit/work/collect_dpo_r.py
rm -rf /work/r3sm/${NM}_i0
TPL_OUT=/work/r3sm/${NM}_i0 nice -n 5 bash ~/r3x/r3_transplant.sh "$NM" "$NP" /work/kit/work/collect_dpo_r.py | tail -2
"$PY" - /work/r3sm/${NM}_i0 "$P/r3gen/${NM}_i0" <<'PY'
import glob, json, os, shutil, sys
import numpy as np
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); n = k = 0
for f in sorted(glob.glob(src + "/*.npz")):
    try:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]; L = len(z["state_0"])
    except Exception:
        continue
    n += 1
    if e.get("success") and not e.get("collided") and 4 <= L <= 300:
        shutil.copy2(f, os.path.join(dst, os.path.basename(f))); k += 1
print(f"  成功を写した: {k}/{n} → {dst}")
PY
say "RAMEKIN_BOX_DONE($NM)"
