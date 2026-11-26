#!/usr/bin/env python
"""★ 10/04 先生の DPO の組を目で見る。組ごとに 正面画像(t0、学習と同じ前処理) / 上から見た xy / 横から見た xz。
橙 = R1 の続き(失敗)、緑 = 先生、× = 閉じた所、赤 = 対象、青 = 行き先、灰 = 他の物(R1 の記録の注釈 objpos の t0)。
  ./venv/bin/python work/teacher/pairs_look.py work/dpo_pairs/teacher_pairs.json --n 8 --out work/vision_check/teacher_pairs_look.png"""
import argparse, io, json, math, random, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "oft"))
import convert_data as cd  # noqa: E402


def prep(jpg):
    a = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), np.uint8)[::-1, ::-1]
    return Image.fromarray(a).resize((224, 224), Image.LANCZOS)


def first_close(act, t_from=0, k=3):
    g = act[:, 6] > 0
    for t in range(t_from, len(g) - k + 1):
        if g[t:t + k].all():
            return t
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher-dirs", default="work/teacher/full_*")
    ap.add_argument("--out", default=str(R / "work/vision_check/teacher_pairs_look.png"))
    a = ap.parse_args()
    pairs = json.loads(Path(a.pairs).read_text()); random.Random(a.seed).shuffle(pairs); pairs = pairs[:a.n]
    tfiles = {p.name: p for p in R.glob(a.teacher_dirs + "/*.npz")} if "*" in a.teacher_dirs else {}
    fig, axs = plt.subplots(len(pairs), 3, figsize=(13, 4.1 * len(pairs)))
    axs = np.atleast_2d(axs)
    for r, pr in enumerate(pairs):
        pool, fname, ep, t0 = pr["l"]
        d = np.load(R / "work" / pool / fname, allow_pickle=True)
        st = np.asarray(d[f"state_{ep}"], np.float32); ac = np.asarray(d[f"action_{ep}"], np.float32)
        fr = cd.jpeg_list(d[f"front_{ep}"])
        _wn = pr["w"][1][:-4]   # 10/05: 良い側の名前は <走行>__<元の名前>.npz(同じ名前の R1 ファイルが別プールにあるため)
        _tf = (R / "work/teacher" / _wn.split("__", 1)[0] / (_wn.split("__", 1)[1] + ".npz")) if "__" in _wn else tfiles.get(pr["w"][1])
        tz = np.load(_tf, allow_pickle=True) if _tf is not None and Path(_tf).exists() else None
        ts = np.asarray(tz["teacher_state"], np.float32) if tz is not None else None
        ta = np.asarray(tz["teacher_action"], np.float32) if tz is not None else None
        axs[r, 0].imshow(prep(fr[t0])); axs[r, 0].axis("off")
        axs[r, 0].set_title(f"{pr['task'][:46]}\n{pr['cat']} / R1 {pr['r1']} / t0={t0}", fontsize=8)
        sc = R / "work" / f"{pool}_objpos" / (fname[:-4] + ".objpos.npz")
        objs = None
        if sc.exists():
            z = np.load(sc, allow_pickle=True); m = json.loads(str(z["meta"]))
            if f"objpos_{ep}" in z.files:
                op = np.asarray(z[f"objpos_{ep}"], np.float32); kinds = m.get("objkinds") or ["o"] * len(m["objnames"])
                objs = [(n, op[min(t0, len(op) - 1), j], ("r" if n == m.get("target_obj") else "b" if n == m.get("dest_obj") else "0.6"))
                        for j, n in enumerate(m["objnames"]) if kinds[j] == "o"]
        for c, (i0, i1) in enumerate(((0, 1), (0, 2))):
            ax = axs[r, c + 1]
            if objs:
                for n, p, col in objs:
                    ax.scatter(p[i0], p[i1], c=col, s=40, alpha=0.8); ax.annotate(n.replace("_1", "")[:14], (p[i0], p[i1]), fontsize=6, color=col)
            e1 = st[t0:min(len(st), t0 + 80), :3]
            ax.plot(e1[:, i0], e1[:, i1], color="orange", lw=1.8, label="R1 の続き")
            tc = first_close(ac, t0)
            if tc >= 0: ax.scatter(st[tc, i0], st[tc, i1], marker="x", c="orange", s=70)
            if ts is not None:
                k = first_close(ta)
                e2 = ts[: (k + 20 if k >= 0 else len(ts)), :3]
                ax.plot(e2[:, i0], e2[:, i1], color="green", lw=1.8, label="先生")
                if k >= 0: ax.scatter(ts[k, i0], ts[k, i1], marker="x", c="green", s=70)
            ax.scatter(st[t0, i0], st[t0, i1], c="k", s=25)
            ax.set_aspect("equal", adjustable="datalim"); ax.tick_params(labelsize=6)
            ax.set_title(("上から(x-y)" if c == 0 else "横から(x-z)") + f"  cos {pr['cos']} 速さ比 {pr['speed']} off {pr.get('off')}", fontsize=8)
            if r == 0 and c == 0: ax.legend(fontsize=7, loc="best", prop={"family": "Hiragino Sans"})
    for ax in axs.flat:
        for t in [ax.title] + ax.texts:
            t.set_fontfamily("Hiragino Sans")
    plt.tight_layout(); plt.savefig(a.out, dpi=80); print("→", a.out)


if __name__ == "__main__":
    main()
