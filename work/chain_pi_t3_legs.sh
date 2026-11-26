#!/bin/zsh
# 【広い逆転タスク版 2026-09-09】chain_pi_t3_official.sh を、生成した多タスクの手続きデモ用に写したもの。
# 狙いは1点: **学習タスクを 4 から数十に増やすと、学習外の逆転タスクが動くか**。
#   これまでの T3 学習は全部「壊れた反転データ×多タスク」か「良いデータ×4タスク」で、
#   「良いデータ×多タスク」は一度も試していない([[parc2026-t3-bench-memorization]])。
# 物差しは work/t3_bench(34、基準線あり)。学習からの除外は bench ∪ bench2 の和集合で二重に守る。
# ★ 学習タスクの成功率で判断しない。前回それで 79/100 を選び、本番 0.000 だった。
# ★ MPS 15GB級学習と sim は同居させない → replay / reverse_harvest の完走を待ってから始める。
set -uo pipefail
# ★ 2026-09-11 legs 版: POLICY_INIT(起点の重み)と EVAL_BENCH/EVAL_HOLDOUT(=0 で省略)を追加した chain_pi_t3_broad.sh の写し
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
# ★ paligemma のトークナイザは finals_pi/model_weights/hf_cache にある(policy_server.py と同じ)。
#   trainer は HF_HUB_OFFLINE=1 を立てるが cache の場所は指定しないので、~/.cache に無いと落ちる(2026-09-03 実測)
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
TAG=${TAG:-broad}
DATA=${DATA:-work/pool_t3_broad}
STEPS=${STEPS:-2000}
TRAINER=${TRAINER:-work/train_sft_pi05.py}   # chain5: work/train_sft_pi05_fast.py
EXTRA=${EXTRA:-}                              # 例 "--k-noise 4 --device mps"
# ★ ディスクガード: checkpoint 7.5〜10GB + 途中保存。空き 20GB 未満なら学習に入らない(9/4 に枯渇で保存失敗)
FREE=$(df -g / | tail -1 | awk "{print \$4}"); [ "$FREE" -ge 20 ] || { echo "★ 空き ${FREE}GB < 20GB。学習を始めない"; exit 1; }

echo "=== sim 完走待ち $(date '+%m/%d %H:%M') ==="
while pgrep -f "replay_human.py|reverse_harvest.py|rh_official.py|harvest_search.py|make_pool_init.py" > /dev/null; do sleep 120; done
echo "=== 前処理 $(date '+%m/%d %H:%M') ==="
rm -rf work/pool_${TAG}_flat
./venv/bin/python oft_gpu/rev_to_dpo.py --src "$DATA" \
  --out work/pool_${TAG}_flat --exclude work/evalcfg/t3_ruler_stems.txt || exit 1
n=$(ls work/pool_${TAG}_flat/*.npz 2>/dev/null | wc -l | tr -d " ")
[ "$n" -ge ${MINFILES:-10} ] || { echo "★ 変換後 ${MINFILES:-10}ファイル未満($n)"; exit 1; }

./venv/bin/python - "$TAG" <<'PY'
import numpy as np, json, csv, glob, pathlib, sys
tag = sys.argv[1]; rows = []
for f in sorted(glob.glob(f"work/pool_{tag}_flat/*.npz")):
    p = pathlib.Path(f); m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    rows.append({"task_id": m.get("task_id", p.stem), "file": p.name, "suite": m.get("suite", "libero_90"),
                 "category": m.get("category", "Human Demo"), "category_official": m.get("category", "Human Demo"),
                 "difficulty_level": "3", "n_ep": len(m.get("episodes", [])),
                 "n_success": sum(1 for e in m.get("episodes", []) if e.get("success"))})
with open(f"work/t3_labels_{tag}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"ラベル {len(rows)} 行 / 成功 {sum(r['n_success'] for r in rows)} 本 → work/t3_labels_{tag}.csv")
PY

# 分布ゲート(反転チェーンと同一): |z|>5 が GATE_MAX(既定0.05)% 超なら止まる
# ★ 人手デモ(libero_90)は roll だけ 1.75% が >5σ(最大9.6σ、SIG は π₀.₅ 自己ロールアウト由来 0.039)。
#   合成データ向けの歯止めなので、人手データでは GATE_MAX=0.5 で通す(2026-09-03。クリップは点質量を作るので触らない)
./venv/bin/python - "$TAG" <<'PY'
import numpy as np, glob, sys
SIG = np.array([0.336, 0.378, 0.445, 0.039, 0.063, 0.078, 0.999])
A = np.concatenate([np.asarray(np.load(f, allow_pickle=True)[k], np.float64)
                    for f in glob.glob(f"work/pool_{sys.argv[1]}_flat/*.npz")
                    for k in np.load(f, allow_pickle=True).files if k.startswith("action_")])
Z = np.abs(A[:, :6] / SIG[:6]); bad = 100 * (Z > 5).mean()
for i, nm in enumerate(["x", "y", "z", "roll", "pitch", "yaw"]):
    print(f"  {nm:6} |z|中央 {np.median(Z[:,i]):5.2f} 最大 {Z[:,i].max():6.2f} %>5 {100*(Z[:,i]>5).mean():.2f}")
import os
gmax = float(os.environ.get("GATE_MAX", "0.05"))
print(f"★ゲート |z|>5 = {bad:.3f}%  (frames {len(A):,})  上限 {gmax}%"); sys.exit(0 if bad < gmax else 1)
PY
[ $? -eq 0 ] || { echo "★ 分布ゲート FAIL。学習に進まない"; exit 1; }

echo "=== 学習開始(v044起点, ${STEPS}step) $(date '+%m/%d %H:%M') ==="
./venv/bin/python "$TRAINER" ${=EXTRA} \
  --policy "${POLICY_INIT:-finals_pi/model_weights/policy}" \
  --data work/pool_${TAG}_flat --labels work/t3_labels_${TAG}.csv \
  --holdout 0 --holdout-file work/evalcfg/t3_ruler_stems.txt \
  --boundary-stride 1 --surface expert --lr 2.5e-5 --steps "$STEPS" \
  --batch 2 --save-every 1000 --save-full \
  --out work/sft_t3_${TAG} > work/t3_sft_${TAG}.log 2>&1
echo "学習終了 $(date '+%H:%M')"
rm -rf "work/pool_${TAG}_flat"   # 派生物(3〜5GB)。checkpoint 保存の前に消して空きを作る(9/5 に枯渇で保存失敗)
[ -d work/sft_t3_${TAG}/checkpoint ] || { echo "★ checkpoint 無し"; tail -5 work/t3_sft_${TAG}.log; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json \
         policy_preprocessor_step_2_normalizer_processor.safetensors \
         policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_${TAG}/checkpoint/$f" ] || cp "finals_pi/model_weights/policy/$f" "work/sft_t3_${TAG}/checkpoint/$f"
done
./venv/bin/python - "$TAG" <<'PY'
import hashlib, sys, pathlib
p = pathlib.Path(f"work/sft_t3_{sys.argv[1]}/checkpoint/model.safetensors")
print("checkpoint sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16], p.stat().st_size)
PY

echo "=== 評価(公式4タスク×25ep init注入 + holdout 50×2) $(date '+%m/%d %H:%M') ==="
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_${TAG}/checkpoint" policy
cd ~/dev/PARC2026_pre
PORT=8037
# ★ 評価(policy_server + sim)の前に採取 sim の完走を待つ(学習中は同居可、評価とは不可)
while pgrep -f "rh_official.py|harvest_search.py" > /dev/null; do sleep 120; done
echo "=== 採取 sim 無しを確認、評価開始 $(date "+%m/%d %H:%M") ==="
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_${TAG}_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/t3_${TAG}_server.log && { echo "★ サーバ起動失敗"; tail -12 work/t3_${TAG}_server.log; break; }
  sleep 5
done
PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 25 \
  --out work/eval_t3${TAG}_official.json > work/eval_t3${TAG}_official.log 2>&1
# ★ 物差しは **work/t3_bench**(34 タスク)。理由は基準線がここにあるから:
#     t3oft 45k = 0/68(タスク別データあり) / f5rep = 30 タスク分の対応データあり
#   bench2 は成立検査済みだが基準線が無く、対応比較ができない。
#   学習候補からは t3_bench の 34 タスクを除外済み(2026-09-09、E の stem 変更で 3 本混入していた)。
#   ★ 初期状態は **bddl からサンプル**のまま。基準線と条件を揃えるため(pruned_init を入れると別の物差しになる)。
if [ "${EVAL_BENCH:-1}" = 1 ]; then
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_bench \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 \
  --out work/eval_t3${TAG}_bench.json > work/eval_t3${TAG}_bench.log 2>&1
fi
if [ "${EVAL_HOLDOUT:-1}" = 1 ]; then
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:$PORT --limit 50 --episodes 2 \
  --out work/eval_t3${TAG}_holdout.json > work/eval_t3${TAG}_holdout.log 2>&1
fi
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
echo "--- 公式"; tail -8 work/eval_t3${TAG}_official.log
echo "--- bench(物差し 34 タスク)"; grep -E "★ 成功|done が立った|掴めた" work/eval_t3${TAG}_bench.log | tail -3
echo "--- 旧 holdout(過去比較用)"; grep "成功" work/eval_t3${TAG}_holdout.log | tail -2
echo "=== π 人手SFT+評価 完了 $(date '+%m/%d %H:%M') ==="
