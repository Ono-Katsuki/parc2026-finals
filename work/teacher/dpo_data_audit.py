#!/usr/bin/env python
"""★ 10/05 r2dpo の学習データの量と品質(ユーザーの指示)。
  量: 組(K 別・カテゴリ・基タスク・元の失敗 1 本あたり)、行動の学習に使う R1 自身の成功例。
  壊れ: 画像が読めるか・真っ黒でないか・状態と行動が有限か・良い側の 8 step が揃うか・グリッパが ±1 か。
  先生の行動の質: 良い側のチャンク(8×7)を R1 の成功例のチャンクと同じ物差しで(|z|・上限張り付き・並進/回転の大きさ・チャンク内の jerk・グリッパの切り替え)。
  ./venv/bin/python work/teacher/dpo_data_audit.py --pairs work/dpo_pairs/teacher_pairs_path.json
"""
from __future__ import annotations
import argparse, io, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "oft"))
from convert_data import jpeg_list  # noqa: E402
ST = json.load(open(R / "work/f5rep27000_srv/model_weights/policy/dataset_statistics.json"))
POOLS = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"]
VIEW = re.compile(r"_view_.*$|_add_\d+$|_level\d.*$|_table_\d+$|_language_\d+$|_light_.*$|_tb_\d+$|_noise_\d+$")


def base(tid):
    return VIEW.sub("", tid)


def suite_of_task():
    tc = json.load(open(R / "work/evalcfg/tc.json"))
    return {t["name"]: s for s, L in tc.items() for t in L}


def chunk_metrics(c, suite):
    c = np.asarray(c, np.float64)
    s = ST.get(suite, ST["libero_spatial"])["action"]
    z = np.abs((c[:, :6] - np.array(s["mean"][:6])) / np.array(s["std"][:6]))
    tr = np.linalg.norm(c[:, :3], axis=1); ro = np.linalg.norm(c[:, 3:6], axis=1)
    j = np.sqrt((np.diff(c[:, :6], n=3, axis=0) ** 2).sum(1).mean()) if len(c) >= 4 else np.nan
    g = np.sign(c[:, 6]); flips = int((np.diff(g) != 0).sum())
    return {"zmax": float(z.max()), "zrot": float(z[:, 3:6].max()), "sat": float((np.abs(c[:, :6]) >= 0.9).any(1).mean()),
            "tr": float(tr.mean()), "ro": float(ro.mean()), "jerk": float(j), "flips": flips,
            "g_ok": bool(np.all(np.isin(np.round(c[:, 6], 3), [-1.0, 1.0])))}


def summarize(name, rows):
    if not rows:
        print(f"  {name}: 0"); return
    a = {k: np.array([r[k] for r in rows], np.float64) for k in ("zmax", "zrot", "sat", "tr", "ro", "jerk", "flips")}
    print(f"  {name:14s} n={len(rows):5d} | 並進 中央 {np.median(a['tr']):.3f} 95% {np.percentile(a['tr'],95):.3f} | 回転 中央 {np.median(a['ro']):.3f} 95% {np.percentile(a['ro'],95):.3f}"
          f" | |z|>3 {np.mean(a['zmax']>3)*100:4.1f}% |z|>5 {np.mean(a['zmax']>5)*100:4.1f}%(回転だけ >5 {np.mean(a['zrot']>5)*100:4.1f}%)"
          f" | 張り付き {np.mean(a['sat'])*100:4.1f}% | jerk 中央 {np.nanmedian(a['jerk']):.3f} 95% {np.nanpercentile(a['jerk'],95):.3f}"
          f" | グリッパ切替あり {np.mean(a['flips']>0)*100:4.1f}% | ±1 以外 {sum(not r['g_ok'] for r in rows)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(R / "work/dpo_pairs/teacher_pairs_path.json"))
    ap.add_argument("--root", default=str(R / "work"))
    ap.add_argument("--ref-n", type=int, default=3000, help="比べる R1 の成功例のチャンク数")
    a = ap.parse_args()
    root = Path(a.root); P = json.loads(Path(a.pairs).read_text()); sot = suite_of_task()
    print(f"=== 量: 組 {len(P)}")
    kc = Counter(p.get("path_k", 0) for p in P)
    print("  K 別:", dict(sorted(kc.items())))
    srcs = Counter(tuple(p.get("src", p["l"][:3])) for p in P)
    print(f"  元の R1 の失敗 {len(srcs)} 本、1 本あたりの組: 中央 {np.median(list(srcs.values())):.0f}・最大 {max(srcs.values())}"
          f"(検証に外すのは元エピソードの 15% ≈ {round(len(srcs)*0.15)} 本)")
    tids = Counter(); cats = Counter(); r1 = Counter(); bases = Counter()
    metas = {}
    for p in P:
        key = (p["l"][0], p["l"][1])
        if key not in metas:
            z = np.load(root / key[0] / key[1], allow_pickle=True)
            mm = z["meta"]; metas[key] = json.loads(str(mm.item() if mm.shape == () else mm))
        m = metas[key]; tid = m["task_id"]
        cats[m.get("category") or p.get("cat")] += 1; bases[base(tid)] += 1; r1[p.get("r1")] += 1
    print("  カテゴリ:", dict(cats.most_common()))
    print("  R1 の元の失敗:", dict(r1.most_common()))
    tot = sum(bases.values()); top = bases.most_common(5)
    print(f"  基タスク {len(bases)} 種、上位 3 で {sum(v for _, v in top[:3])/tot*100:.0f}%:")
    for b, v in top:
        print(f"    {v:4d} {b[:80]}")
    # R1 自身の成功例(行動の学習)
    n_f = n_ep = n_ok = n_fr = 0
    for pool in POOLS:
        for f in sorted((root / pool).glob("*.npz")):
            if f.name.endswith(".objpos.npz"):
                continue
            n_f += 1
            try:
                z = np.load(f, allow_pickle=True); mm = z["meta"]; m = json.loads(str(mm.item() if mm.shape == () else mm))
            except Exception:
                continue
            for e in m.get("episodes", []):
                n_ep += 1
                if e.get("success") and not e.get("collided") and e.get("steps", 0) < 300:
                    n_ok += 1; n_fr += int(e.get("steps", 0)) // 8
    print(f"  行動の学習(R1 自身、{'+'.join(POOLS)}): ファイル {n_f}・エピソード {n_ep}・成功 {n_ok}(stride 8 で約 {n_fr:,} サンプル)")

    print("\n=== 壊れの点検(全組)")
    bad = Counter(); dark = []; cache = {}
    rows = defaultdict(list)
    for p in P:
        k = p.get("path_k", 0)
        lp, lf, lep, t = p["l"]; wp, wf, wep, wt = p["w"]
        if (lp, lf) not in cache:
            z = np.load(root / lp / lf, allow_pickle=True)
            cache[(lp, lf)] = {kk: z[kk] for kk in z.files if not kk.startswith("meta")}
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        d = cache[(lp, lf)]
        fr = jpeg_list(d[f"front_{lep}"]); wr = jpeg_list(d[f"wrist_{lep}"]); st = np.asarray(d[f"state_{lep}"], np.float64)
        if t >= len(fr) or t >= len(wr) or t >= len(st):
            bad["観測が t まで無い"] += 1; continue
        if not np.all(np.isfinite(st[t])):
            bad["状態が有限でない"] += 1
        from PIL import Image
        im = np.asarray(Image.open(io.BytesIO(fr[t])))
        if im.ndim != 3 or im.shape[2] != 3:
            bad["画像の形"] += 1
        if im.mean() < 8:
            dark.append((k, lf[:50], t))
        wa = np.load(root / wp / wf, allow_pickle=True)[f"action_{wep}"] if (wp, wf) not in cache else cache[(wp, wf)][f"action_{wep}"]
        wa = np.asarray(wa, np.float64)
        if wt + 8 > len(wa):
            bad["良い側の 8 step が揃わない"] += 1; continue
        c = wa[wt: wt + 8]
        if not np.all(np.isfinite(c)) or np.abs(c[:, :6]).max() > 1.0 + 1e-6:
            bad["行動が有限でない/範囲外"] += 1
        mt = metas[(lp, lf)]
        rows[f"先生 K={k}"].append(chunk_metrics(c, sot.get(mt["task_id"], "libero_spatial")))
        if k == 0:
            la = np.asarray(d[f"action_{lep}"], np.float64)[t: t + 8]
            if len(la) == 8:
                rows["R1 の記録(負け側の元)"].append(chunk_metrics(la, sot.get(mt["task_id"], "libero_spatial")))
    print("  問題:", dict(bad) or "なし", f"| 真っ黒(平均輝度<8)の観測 {len(dark)}" + (f" 例 {dark[:3]}" if dark else ""))

    print("\n=== 行動の質(良い側のチャンク vs R1 の成功例のチャンク、R1 の統計で z 化)")
    # R1 の成功例から、推論の境界(t mod 8 = 0)のチャンクを抜く
    ref = []; rng = random.Random(0); files = []
    for pool in POOLS:
        files += [f for f in sorted((root / pool).glob("*.npz")) if not f.name.endswith(".objpos.npz")]
    rng.shuffle(files)
    for f in files:
        if len(ref) >= a.ref_n:
            break
        z = np.load(f, allow_pickle=True); mm = z["meta"]; m = json.loads(str(mm.item() if mm.shape == () else mm))
        for i, e in enumerate(m.get("episodes", [])):
            if not (e.get("success") and not e.get("collided")) or f"action_{i}" not in z.files:
                continue
            ac = np.asarray(z[f"action_{i}"], np.float64)
            ts = list(range(0, len(ac) - 8, 8)); rng.shuffle(ts)
            for t0 in ts[:3]:
                ref.append(chunk_metrics(ac[t0: t0 + 8], sot.get(m["task_id"], "libero_spatial")))
    summarize("R1 の成功例", ref)
    for name in sorted(rows):
        summarize(name, rows[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
