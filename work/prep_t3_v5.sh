#!/bin/bash
# 本生産(pool_t3_v5)完了後の前処理: 平坦化 → ラベル → 分布確認。
# 学習は分布確認が通ってから手動で起動する（ゲートを自動で越えない）。
set -uo pipefail
H="$HOME/dev/PARC2026_pre"
cd "$H"

# 1) シャード出力を1階層に集める（学習ローダは *.npz を非再帰 glob）
rm -rf work/pool_t3_v5_flat && mkdir -p work/pool_t3_v5_flat
n=0
for f in work/pool_t3_v5/s*/*.npz; do
  b=$(basename "$f")
  [ "$b" = "_diag.json" ] && continue
  ln -s "../../$f" "work/pool_t3_v5_flat/$b" 2>/dev/null && n=$((n+1))
done
echo "平坦化 $n 本"

# 2) ラベル CSV（build_index は file/task_id/category/difficulty_level を読む）
./venv/bin/python - <<'PY'
import numpy as np, json, csv, glob, pathlib
rows=[]
for f in sorted(glob.glob("work/pool_t3_v5_flat/*.npz")):
    p=pathlib.Path(f)
    try: m=json.loads(str(np.load(f,allow_pickle=True)["meta"]))
    except Exception as e: print("読めない",p.name,e); continue
    rows.append({"task_id":m.get("task_id",p.stem),"file":p.name,
                 "suite":"libero_t3","category":"Track3 Reversal",
                 "category_official":"Track3 Reversal","difficulty_level":"3",
                 "n_ep":len(m.get("episodes",[])),
                 "n_success":sum(1 for e in m.get("episodes",[]) if e.get("success"))})
with open("work/t3_labels_v5.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"ラベル {len(rows)} 行 → work/t3_labels_v5.csv")
PY

# 3) 分布確認（ゲート）: 正規化 |z|>5 が 0% でなければ学習に進まない
./venv/bin/python - <<'PY'
import numpy as np, glob
SIG=np.array([0.336,0.378,0.445,0.039,0.063,0.078,0.999])
A=[]
for f in glob.glob("work/pool_t3_v5_flat/*.npz"):
    d=np.load(f,allow_pickle=True)
    for k in d.files:
        if k.startswith("action_"): A.append(np.asarray(d[k],np.float64))
A=np.concatenate(A); Z=np.abs(A[:,:6]/SIG[:6])
bad=100*(Z>5).mean()
print(f"デモ {len(glob.glob('work/pool_t3_v5_flat/*.npz'))} 本 / {len(A)} step")
for i,n in enumerate(["x","y","z","roll","pitch","yaw"]):
    print(f"  {n:6} |z|中央 {np.median(Z[:,i]):5.2f}  |z|最大 {Z[:,i].max():6.2f}  %>5 {100*(Z[:,i]>5).mean():.2f}")
print(f"★ゲート |z|>5 全体 = {bad:.3f}%  →", "PASS" if bad < 0.05 else "FAIL 学習に進まない")
PY
