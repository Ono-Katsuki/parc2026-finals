#!/bin/zsh
# 反転採取の完走を待って、π₀.₅(v044起点)を反転プールで SFT → holdout/公式例題を評価する。
# レシピは v4 実証版そのまま: expert面 / lr2.5e-5 / 2000step / boundary-stride 1
# (反転デモは再生記録なので全フレーム整合)。exec-weight は独立再現しなかったので既定(無効)。
# ★ MPS 15GB級学習と CPU sim は2本まで → 採取4シャードの完走後にしか始めない。
set -uo pipefail
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"

echo "=== 採取完走待ち $(date '+%m/%d %H:%M') ==="
while pgrep -f "reverse_harvest.py" > /dev/null; do sleep 120; done
echo "=== 採取完了。前処理開始 $(date '+%m/%d %H:%M') ==="

# 1) dpo スキーマへ変換(平坦化・一意名・holdout除外込み)。
# ★ 反転プールの素の npz は episodes に seed/success/collided が無く、画像も object 配列。
#   π 側の load_episodes は両方を要求するので rev_to_dpo で正規化する(OFT側と同一処理)。
rm -rf work/pool_t3_rev_flat
./venv/bin/python oft_gpu/rev_to_dpo.py --src work/pool_t3_rev \
  --out work/pool_t3_rev_flat --exclude work/evalcfg/t3_holdout_stems.txt || exit 1
n=$(ls work/pool_t3_rev_flat/*.npz 2>/dev/null | wc -l | tr -d " ")
[ "$n" -ge 100 ] || { echo "★ 変換後 100本未満($n)。採取が失敗している"; exit 1; }

# 2) ラベル CSV
./venv/bin/python - <<'PY'
import numpy as np, json, csv, glob, pathlib
rows = []
for f in sorted(glob.glob("work/pool_t3_rev_flat/*.npz")):
    p = pathlib.Path(f)
    try:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    except Exception as e:
        print("読めない", p.name, e); continue
    rows.append({"task_id": m.get("task_id", p.stem), "file": p.name,
                 "suite": "libero_t3", "category": "Track3 Reversal",
                 "category_official": "Track3 Reversal", "difficulty_level": "3",
                 "n_ep": len(m.get("episodes", [])),
                 "n_success": sum(1 for e in m.get("episodes", []) if e.get("success"))})
with open("work/t3_labels_rev.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"ラベル {len(rows)} 行 → work/t3_labels_rev.csv")
PY

# 3) 分布ゲート: |z|>5 が 0.05% 超なら止まる(自動でゲートを越えない)
./venv/bin/python - <<'PY'
import numpy as np, glob, sys
SIG = np.array([0.336, 0.378, 0.445, 0.039, 0.063, 0.078, 0.999])
A = []
for f in glob.glob("work/pool_t3_rev_flat/*.npz"):
    d = np.load(f, allow_pickle=True)
    for k in d.files:
        if k.startswith("action_"):
            A.append(np.asarray(d[k], np.float64))
A = np.concatenate(A); Z = np.abs(A[:, :6] / SIG[:6])
bad = 100 * (Z > 5).mean()
for i, nm in enumerate(["x", "y", "z", "roll", "pitch", "yaw"]):
    print(f"  {nm:6} |z|中央 {np.median(Z[:,i]):5.2f} 最大 {Z[:,i].max():6.2f} %>5 {100*(Z[:,i]>5).mean():.2f}")
print(f"★ゲート |z|>5 = {bad:.3f}%")
sys.exit(0 if bad < 0.05 else 1)
PY
[ $? -eq 0 ] || { echo "★ 分布ゲート FAIL。学習に進まない"; exit 1; }

echo "=== 学習開始(v044起点・約5h) $(date '+%m/%d %H:%M') ==="
./venv/bin/python work/train_sft_pi05.py \
  --policy finals_pi/model_weights/policy \
  --data work/pool_t3_rev_flat --labels work/t3_labels_rev.csv \
  --holdout 0 --holdout-file work/evalcfg/t3_holdout_stems.txt \
  --boundary-stride 1 --surface expert --lr 2.5e-5 --steps 2000 \
  --batch 2 --save-every 200 --save-full \
  --out work/sft_t3_rev > work/t3_sft_rev.log 2>&1
echo "学習終了 $(date '+%H:%M')"
[ -d work/sft_t3_rev/checkpoint ] || { echo "★ checkpoint 無し"; tail -5 work/t3_sft_rev.log; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json \
         policy_preprocessor_step_2_normalizer_processor.safetensors \
         policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_rev/checkpoint/$f" ] || cp "finals_pi/model_weights/policy/$f" "work/sft_t3_rev/checkpoint/$f"
done

echo "=== 評価(holdout 50x2 + 公式例題 4x4) ==="
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy
ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_rev/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_rev_server.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 50 --episodes 2 \
  --out work/eval_t3rev_holdout.json > work/eval_t3rev_holdout.log 2>&1
./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --server-url http://127.0.0.1:8033 --limit 0 --episodes 4 \
  --out work/eval_t3rev_official.json > work/eval_t3rev_official.log 2>&1
kill $SRV 2>/dev/null
sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
grep "成功" work/eval_t3rev_holdout.log | tail -2
grep "成功" work/eval_t3rev_official.log | tail -2
echo "=== π反転SFT+評価 完了 $(date '+%m/%d %H:%M') ==="
