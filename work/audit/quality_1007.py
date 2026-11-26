#!/usr/bin/env python3
"""10/07 データ品質の点検(ユーザーの指示)。Pod の学習(r2tsel2 続き・r2t1sel)の先生の手本と、T3 の新しい素材を同じ物差しで。
各エピソード: 長さ(≤300)・成功/衝突の記録・枚数の整合(画像=状態=行動)・グリッパ(±1、閉じ→開きの回数)・
|z|(ベースの行動統計で 6 次元の最大)・並進の飽和率・jerk・真っ黒/同一の画像・正面と手首の取り違え(同じ画像)・行動列の重複・指示文の有無。
画像は先頭・中間・最後の 3 枚だけ復号。各プールの例 6 本の 3 枚を /tmp/q1007/<pool>.jpg に並べる。"""
import glob, hashlib, io, json, os, sys, collections
from pathlib import Path
import numpy as np
from PIL import Image
R = Path(__file__).resolve().parents[2]


def frames(z, k):
    a = z[k]
    if a.dtype == object:
        return [bytes(x) for x in a]
    b = a.tobytes(); out = []; i = 0
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def dec(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def audit(name, files, mu, sd, nshow=6):
    c = collections.Counter(); zs = []; jerks = []; lens = []; hs = collections.Counter(); bad = collections.defaultdict(list); cats = collections.Counter()
    show = []
    for fi, f in enumerate(files):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        cats[m.get("category", "?")] += 1
        if not (m.get("instruction") or "").strip():
            bad["指示文なし"].append(f)
        eps = m.get("episodes", [{}])
        for e, ep in enumerate(eps):
            if f"action_{e}" not in z.files:
                bad["行動が無い"].append(f); continue
            a = z[f"action_{e}"].astype(np.float64); s = z[f"state_{e}"]; c["本"] += 1
            if not ep.get("success", True) or ep.get("collided", False):
                bad["失敗/衝突の記録"].append(f)
            T = len(a); lens.append(T)
            if T > 300: bad["300 step 超"].append(f)
            fr, wr = frames(z, f"front_{e}"), frames(z, f"wrist_{e}")
            if not (len(fr) == len(wr) == len(s) == T):
                bad["枚数の不一致"].append(f"{os.path.basename(f)} f{len(fr)} w{len(wr)} s{len(s)} a{T}")
            g = a[:, 6]
            if not np.all(np.isin(np.round(g, 3), [-1.0, 1.0])): bad["グリッパが ±1 以外"].append(f)
            sw = int(np.sum(np.diff(np.sign(g)) != 0)); c[f"グリッパ切替 {min(sw, 4)}{'+' if sw >= 4 else ''}"] += 1
            if mu is not None:
                zz = float(np.abs((a[:, :6] - mu) / sd).max()); zs.append(zz)
                if zz > 5: bad["|z|>5"].append(f"{os.path.basename(f)} {zz:.1f}")
            sat = float(np.mean(np.abs(a[:, :3]) >= 0.999)); c["並進飽和 合計"] += sat
            if sat > 0.3: bad["並進の飽和 >30%"].append(f"{os.path.basename(f)} {sat:.2f}")
            if T > 3: jerks.append(float(np.mean(np.abs(np.diff(a[:, :6], n=2, axis=0)))))
            h = hashlib.md5(np.round(a, 4).tobytes()).hexdigest(); hs[h] += 1
            idx = [0, T // 2, T - 1]
            try:
                F = [dec(fr[i]) for i in idx]; W = [dec(wr[i]) for i in idx]
            except Exception as ex:
                bad["画像が読めない"].append(f"{os.path.basename(f)} {type(ex).__name__}"); continue
            if any(x.mean() < 3 for x in F + W): bad["真っ黒な画像"].append(os.path.basename(f))
            if any(np.array_equal(F[i], W[i]) for i in range(3)): bad["正面=手首"].append(os.path.basename(f))
            if np.array_equal(F[0], F[2]): bad["最初=最後(動いていない)"].append(os.path.basename(f))
            c[f"画像 {F[0].shape[1]}x{F[0].shape[0]}"] += 1
            if len(show) < nshow and fi % max(1, len(files) // nshow) == 0 and e == 0:
                show.append(np.concatenate([np.concatenate(F, 1), np.concatenate(W, 1)], 0))
    dup = sum(v - 1 for v in hs.values() if v > 1)
    n = c["本"]
    print(f"\n=== {name}: ファイル {len(files)}・エピソード {n}")
    print(f"  カテゴリ {dict(cats.most_common(8))}")
    print(f"  長さ 中央 {int(np.median(lens))}・最大 {max(lens)}|jerk 中央 {np.median(jerks):.4f}|並進飽和 平均 {c['並進飽和 合計'] / max(1, n):.3f}"
          + (f"|z 最大の中央 {np.median(zs):.2f}・95% {np.percentile(zs, 95):.2f}" if zs else ""))
    print("  " + "・".join(f"{k} {v}" for k, v in sorted(c.items()) if k.startswith(("グリッパ切替", "画像 "))))
    print(f"  行動列の重複 {dup}")
    for k, v in bad.items():
        print(f"  ★ {k}: {len(v)}  例 {v[:3]}")
    if not bad:
        print("  問題なし")
    if os.environ.get("Q_BAD_JSON"):   # ★ 10/10 学習前の門: 引っかかったファイルを書き出して配合から外す
        json.dump({k: list(v) for k, v in bad.items()}, open(os.environ["Q_BAD_JSON"], "w"), ensure_ascii=False)
    if show:
        os.makedirs("/tmp/q1007", exist_ok=True)
        h = min(x.shape[0] for x in show); w = min(x.shape[1] for x in show)
        Image.fromarray(np.concatenate([x[:h, :w] for x in show], 0)).resize((w // 2, h * len(show) // 2)).save(f"/tmp/q1007/{name}.jpg", quality=80)


def main():
    st = json.load(open(R / "work/f5rep27000_srv/model_weights/policy/dataset_statistics.json"))["libero_spatial"]["action"]   # teacher_x の |z| と同じ統計
    mu = np.array(st["mean"][:6], np.float64); sd = np.array(st["std"][:6], np.float64)
    which = sys.argv[1:] or ["t1sel", "t3x", "t3xj", "combo_l90", "combo_lp", "lang_lp"]
    W = R / "work"
    for w in which:
        if w == "t1sel":
            lst = [l.strip() for l in open(W / "evalcfg/r2t1sel_files.txt") if l.strip()]
            audit("r2t1sel_teacher", [str(W / "pool_teacher_sft" / f) for f in lst], mu, sd)
        elif w == "tsel2":
            lst = [l.strip() for l in open(W / "evalcfg/r2tsel2_files.txt") if l.strip()]
            audit("r2tsel2_teacher", [str(W / "pool_teacher_sft" / f) for f in lst], mu, sd)
        else:
            audit(w, sorted(glob.glob(str(W / f"pool_{w}" / "*.npz"))), mu, sd)


if __name__ == "__main__":
    main()
