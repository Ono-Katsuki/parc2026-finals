"""10/04(ユーザーの指示): R1 自身の収集ログから「自分の失敗から学ぶ」対を作る。
悪い側 = 腕が当てた接触(注釈の t_contact、手先が当てた物から 15cm 以内)で失格したエピソードの、接触の手前のフレーム(状態 s_l と記録された行動 a_l)。
良い側 = 同じ task_id の成功(当たらず達成)エピソードの中で、状態が最も近いフレームの行動 a_w(8 月の π の flow-DPO で効いた「状態最近傍」)。
学習側は同じ状態 s_l で a_w ≻ a_l の DPO(OFT は L1 回帰なのでラプラス分布の対数尤度として扱う)。
状態の近さ = 手先の位置(m)+ 手先から見た対象物の位置(m)+ グリッパの開き(×5)。出力: work/dpo_pairs/contact_pairs.json"""
import argparse, collections, glob, json
from pathlib import Path
import numpy as np


def feat(st, op, ti):
    ee = st[:, :3]; g = (st[:, 7:9].sum(1, keepdims=True) if st.shape[1] >= 9 else np.zeros((len(st), 1))) * 5.0
    rel = (op[:len(st), ti] - ee[:len(op)]) if (op is not None and ti >= 0) else np.zeros_like(ee)
    n = min(len(ee), len(rel))
    return np.concatenate([ee[:n], rel[:n], g[:n]], 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="pool_mac_t12,pool_mac_t12_rb,pool_mac_t12_deep")
    ap.add_argument("--root", default="work")
    ap.add_argument("--offsets", default="12,9,6,3", help="接触の何 step 前のフレームを悪い側にするか")
    ap.add_argument("--min-tc", type=int, default=15, help="これより早い接触は置き直しの構造的な接触として外す")
    ap.add_argument("--max-dist", type=float, default=0.06)
    ap.add_argument("--out", default="work/dpo_pairs/contact_pairs.json")
    a = ap.parse_args()
    offs = [int(x) for x in a.offsets.split(",")]
    by_task = collections.defaultdict(lambda: {"good": [], "bad": []})
    n_files = 0
    for pool in a.pools.split(","):
        for f in sorted(glob.glob(f"{a.root}/{pool}/*.npz")):
            if f.endswith(".objpos.npz"):
                continue
            sc = Path(f"{a.root}/{pool}_objpos/{Path(f).stem}.objpos.npz")
            if not sc.exists():
                continue
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
            s = np.load(sc, allow_pickle=True); sm = json.loads(str(s["meta"]))
            names = sm["objnames"]; ti = names.index(sm["target_obj"]) if sm.get("target_obj") in names else -1
            n_files += 1
            for i, (e, se) in enumerate(zip(m["episodes"], sm["episodes"])):
                if not se.get("ok") or f"state_{i}" not in z.files or f"objpos_{i}" not in s.files:
                    continue
                st = np.asarray(z[f"state_{i}"], np.float32); op = np.asarray(s[f"objpos_{i}"], np.float32)
                rec = {"pool": pool, "file": Path(f).name, "ep": i, "cat": m.get("category", "?")}
                if e["success"] and not e.get("collided"):
                    by_task[m["task_id"]]["good"].append((rec, feat(st, op, ti)))
                elif e.get("collided"):
                    tc = int(se.get("t_contact", -1)); ed = se.get("ee_dist")
                    if tc < a.min_tc or ed is None or ed > 0.15:
                        continue
                    F = feat(st, op, ti)
                    for o in offs:
                        t = tc - o
                        if 10 <= t < len(F) - 1:
                            by_task[m["task_id"]]["bad"].append(({**rec, "t": t, "t_contact": tc, "contact_obj": se.get("contact_obj"),
                                                                  "achieved": e["steps"] < 300}, F[t]))
    # ★ 同じ task_id に成功が無ければ、同じ基タスク(摂動違い。場面の配置は同じ)の成功から探す(work/analysis_1002/ep_labels.json の base)
    base_of = {}
    lab = Path("work/analysis_1002/ep_labels.json")
    if lab.exists():
        for r in json.loads(lab.read_text()):
            base_of[r["task"]] = r["base"]
    good_by_base = collections.defaultdict(list)
    for tid, d in by_task.items():
        if tid in base_of:
            good_by_base[base_of[tid]] += d["good"]
    pairs = []; stat = collections.Counter()
    for tid, d in by_task.items():
        if not d["bad"]:
            continue
        good = d["good"]
        if not good and base_of.get(tid) in good_by_base:
            good = good_by_base[base_of[tid]]; stat["基タスクの成功で補った悪いフレーム"] += len(d["bad"])
        if not good:
            stat["良い側の無いタスクの悪いフレーム"] += len(d["bad"]); continue
        d = {"good": good, "bad": d["bad"]}
        G = np.concatenate([F[10:] for _, F in d["good"]]); idx = [(k, t) for k, (_, F) in enumerate(d["good"]) for t in range(10, len(F))]
        for rec, fl in d["bad"]:
            dist = np.linalg.norm(G - fl[None], axis=1); j = int(dist.argmin())
            if dist[j] > a.max_dist:
                stat["近い良い状態が無い"] += 1; continue
            k, t = idx[j]; g = d["good"][k][0]
            pairs.append({"task": tid, "cat": rec["cat"], "d": round(float(dist[j]), 4), "achieved": rec["achieved"],
                          "contact_obj": rec["contact_obj"], "t_contact": rec["t_contact"],
                          "l": [rec["pool"], rec["file"], rec["ep"], rec["t"]], "w": [g["pool"], g["file"], g["ep"], t]})
            stat["対"] += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pairs))
    print(f"ファイル {n_files}、タスク {len(by_task)}、{dict(stat)}")
    c = collections.Counter(p["cat"] for p in pairs); print("カテゴリ別の対:", dict(c.most_common()))
    print("達成したが接触 / 失敗の接触:", sum(p["achieved"] for p in pairs), "/", sum(not p["achieved"] for p in pairs))
    print("距離の中央", round(float(np.median([p["d"] for p in pairs])), 4) if pairs else "-",
          "エピソード数(悪い側)", len({(p["l"][0], p["l"][1], p["l"][2]) for p in pairs}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
