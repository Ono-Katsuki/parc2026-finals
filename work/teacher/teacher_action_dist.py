#!/usr/bin/env python
"""★ 10/04 先生(teacher_v0)の行動が R1 の行動分布に収まるか(DPO の良い側・手本に使う前の点検。servo は bang-bang だった前科)。
比べる相手: 同じエピソードの R1 の行動(t0 以降 = 失敗した続き)と、同じ基タスクの R1 の成功(pool_mac_t12)。
指標: 並進・回転の大きさ、上限張り付き(|a|>=0.9 の割合)、jerk(3 階差の RMS)、R1 の統計での |z|、閉じるまでの step 数・全体の step 数。"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
ST = json.load(open(R / "work/f5rep27000_srv/model_weights/policy/dataset_statistics.json"))
POOLS = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"]


def stats(a):
    a = np.asarray(a, np.float32)
    tr = np.linalg.norm(a[:, :3], axis=1); ro = np.linalg.norm(a[:, 3:6], axis=1)
    sat = float((np.abs(a[:, :6]) >= 0.9).any(1).mean())
    j = float(np.sqrt((np.diff(a[:, :6], n=3, axis=0) ** 2).sum(1).mean())) if len(a) > 4 else np.nan
    return tr, ro, sat, j


def zmax(a, suite):
    s = ST.get(suite, ST["libero_spatial"])["action"]
    z = (np.asarray(a)[:, :6] - np.array(s["mean"][:6])) / np.array(s["std"][:6])
    return np.abs(z)


def first_close(act, k=3):
    g = act[:, 6] > 0
    op = np.nonzero(~g)[0]
    for t in range(int(op[0]) if len(op) else len(g), len(g) - k + 1):
        if g[t:t + k].all():
            return t
    return -1


def main():
    dirs = sys.argv[1:] or ["work/teacher/v0b_sp_fail", "work/teacher/v0b_ob_fail"]
    rows = defaultdict(list)
    succ_cache = {}
    for f in sorted(sum([glob.glob(f"{d}/*.npz") for d in dirs], [])):
        if "/FAIL_" in f:
            continue
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        suite = "libero_object" if m.get("family") == "object" else "libero_spatial"
        ta = np.asarray(z["teacher_action"], np.float32); seg = list(z["teacher_seg"])
        # ★ 同じ名前で中身の違うファイルが pool_mac_t12 と _rb にある → meta の pool か、先頭が一致するプール
        pa = np.asarray(z["prefix_action"], np.float32); ra = None
        for p in ([m["pool"]] if m.get("pool") else POOLS):
            g = R / "work" / p / m["file"]
            if g.exists():
                ra_ = np.asarray(np.load(g, allow_pickle=True)[f"action_{m['ep']}"], np.float32)
                if len(ra_) >= m["t0"] and np.allclose(pa, ra_[:m["t0"]], atol=1e-6):
                    ra = ra_; break
        if ra is None:
            continue
        r_after = ra[m["t0"]:]
        # 同じ基タスクの R1 の成功(閉じるまでの step・全体の step・行動)
        base = re.sub(r"_(view|add|light|table|tb|level\d|noise)\S*$", "", m["task_id"])
        if base not in succ_cache:
            acts = []
            for p in POOLS:
                for g in sorted((R / "work" / p).glob(base[:50] + "*.npz"))[:40]:
                    try:
                        dz = np.load(g, allow_pickle=True); mm = json.loads(str(dz["meta"]))
                        for i, e in enumerate(mm["episodes"]):
                            if e.get("success") and f"action_{i}" in dz.files:
                                acts.append(np.asarray(dz[f"action_{i}"], np.float32))
                    except Exception:
                        pass
            succ_cache[base] = acts[:80]
        tc_t = first_close(ta)
        for name, a in (("先生", ta), ("R1 の続き(失敗)", r_after)):
            tr, ro, sat, j = stats(a); za = zmax(a, suite)
            rows[name].append(dict(tr=float(np.mean(tr)), tr90=float(np.percentile(tr, 90)), ro=float(np.mean(ro)), ro90=float(np.percentile(ro, 90)),
                                   sat=sat, jerk=j, z3=float((za > 3).any(1).mean()), zrot=float(np.percentile(za[:, 3:6].max(1), 99)),
                                   n=len(a), tclose=first_close(a)))
        for a in succ_cache[base][:20]:
            tr, ro, sat, j = stats(a); za = zmax(a, suite)
            tc = first_close(a)
            rows["R1 の成功(同じ基タスク)"].append(dict(tr=float(np.mean(tr)), tr90=float(np.percentile(tr, 90)), ro=float(np.mean(ro)), ro90=float(np.percentile(ro, 90)),
                                                sat=sat, jerk=j, z3=float((za > 3).any(1).mean()), zrot=float(np.percentile(za[:, 3:6].max(1), 99)),
                                                n=len(a), tclose=tc))
        rows["先生の区間"].append({s: seg.count(s) for s in dict.fromkeys(seg)})
    print(f"先生の成功 {len(rows['先生'])} 本")
    keys = [("tr", "並進の大きさ 平均"), ("tr90", "並進 p90"), ("ro", "回転の大きさ 平均"), ("ro90", "回転 p90"), ("sat", "上限張り付き(|a|>=0.9)の割合"),
            ("jerk", "jerk(3階差 RMS)"), ("z3", "|z|>3 の step の割合"), ("zrot", "回転の |z| p99"), ("n", "step 数"), ("tclose", "閉じるまでの step")]
    print(f"{'':28s}" + "".join(f"{k:>22s}" for k in ("先生", "R1 の続き(失敗)", "R1 の成功(同じ基タスク)")))
    for k, lab in keys:
        vals = []
        for name in ("先生", "R1 の続き(失敗)", "R1 の成功(同じ基タスク)"):
            v = [r[k] for r in rows[name] if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k])) and r[k] != -1]
            vals.append(f"{np.median(v):.3f}" if v else "-")
        print(f"{lab:28s}" + "".join(f"{v:>22s}" for v in vals))
    print("先生の区間の step 数(中央):", {s: int(np.median([r.get(s, 0) for r in rows['先生の区間']])) for s in rows["先生の区間"][0]})


if __name__ == "__main__":
    main()
