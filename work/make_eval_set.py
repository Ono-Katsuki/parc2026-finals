"""Track1 の母集団(2,218タスク)から層化抽出で評価セットを作る。

母集団 = LIBERO-plus の task_classification.json のうち
         category が Background Textures / Light Conditions のもの。
         配布 T1_TASKS.csv の4タスクがこの母集団に完全一致することを確認済み。

層 = suite(4) × category(2) × difficulty(L1..L5, None)
各層から母集団の構成比に比例して抽出するので、
本番の非公開タスクセットと同じ分布になることを狙う。

seed 固定なので誰が何回走らせても同じセットが出る。
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

WORK = Path(__file__).resolve().parent
UNIVERSE = WORK / "track1_task_universe.csv"


def load_universe():
    with open(UNIVERSE, newline="") as f:
        return list(csv.DictReader(f))


def stratified_sample(rows, n_total, seed):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in rows:
        key = (r["suite"], r["category"], r["difficulty_level"] or "None")
        strata[key].append(r)

    n_pop = len(rows)
    # 各層の割当を比例配分し、端数は大きい層から配る
    quotas = {}
    frac = {}
    for key, members in strata.items():
        exact = len(members) * n_total / n_pop
        quotas[key] = int(exact)
        frac[key] = exact - int(exact)
    remaining = n_total - sum(quotas.values())
    for key in sorted(frac, key=lambda k: -frac[k])[:remaining]:
        quotas[key] += 1

    picked = []
    for key in sorted(strata):
        k = min(quotas[key], len(strata[key]))
        picked.extend(rng.sample(strata[key], k))
    picked.sort(key=lambda r: (r["suite"], int(r["libero_plus_id"])))
    return picked


def report(rows, label):
    from collections import Counter
    c = Counter((r["suite"], r["category"]) for r in rows)
    d = Counter(r["difficulty_level"] or "None" for r in rows)
    print(f"\n[{label}] {len(rows)} タスク")
    print(f"  {'suite':16} {'Background':>11} {'Light':>7}")
    for s in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        print(f"  {s:16} {c[(s,'Background Textures')]:>11} {c[(s,'Light Conditions')]:>7}")
    print("  難易度: " + "  ".join(f"L{k}:{d[k]}" for k in sorted(d, key=lambda x: (x == "None", x))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40, help="抽出するタスク数")
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    rows = load_universe()
    report(rows, "母集団")
    sample = stratified_sample(rows, args.n, args.seed)
    report(sample, f"抽出 (n={args.n}, seed={args.seed})")

    out = args.out or WORK / f"eval_set_n{args.n}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sample)
    print(f"\n書き出し: {out}")
    print("\n評価コマンド例:")
    ids = " ".join(r["task_id"] for r in sample[:3])
    print(f"  python -m pipeline --server-url http://localhost:8000 --track track1 \\")
    print(f"      --n-episodes 3 --max-steps 600 --tasks {ids} ...")


if __name__ == "__main__":
    main()
