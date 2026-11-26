"""★ 11/12 仕切り箱の手本(refd/cad1)から、本が仕切りの中に立ったまま始まったエピソードだけの見出し(symlink)を作る。
仕切り箱は関節の無い固定具で、reset の seed ごとに ±1.5cm 揺れる。init(本の qpos)と seed の組によっては本が壁に食い込み、静止 10 step のうちに外へ飛ぶ。
判定: 開始時の本の位置が課題内の中央値から 水平 10cm・高さ 3mm 以内(台に落ちた本は +8mm)。
usage: cad_view.py --src work/t3lite/refd/cad1 --out work/t3lite/refd/cad1_a --pat '_51???.npz'"""
import argparse, glob, os, re, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--out"); ap.add_argument("--pat", default="_*.npz"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); G = collections.defaultdict(list)
for f in sorted(glob.glob(a.src + "/*" + a.pat)):
    try: z = np.load(f, allow_pickle=True); p = z["s"][0, :3] + z["y"][0, :3]
    except Exception: continue   # 書きかけ
    G[re.sub(r"_\d+\.npz$", "", os.path.basename(f))].append((f, p))
tot = keep = 0
for t, L in sorted(G.items()):
    P = np.stack([p for _, p in L]); md = np.median(P, 0); ok = (np.linalg.norm(P[:, :2] - md[:2], axis=1) < .10) & (np.abs(P[:, 2] - md[2]) < .003); tot += len(L); keep += int(ok.sum())   # 本の原点は中心でなく、yaw 0/180 で水平に数 cm 違う 2 山になる → 水平はゆるく、高さ(仕切りの底に立つ 0.899)で見る
    for (f, _), k in zip(L, ok):
        d = os.path.join(a.out, os.path.basename(f))
        if k and not os.path.lexists(d): os.symlink(os.path.abspath(f), d)
    print(re.sub(r".*SCENE(\d+).*in_the_([a-z]+)_comp.*", r"S\1 \2", t), f"{int(ok.sum())}/{len(L)}", flush=True)
print("CAD_VIEW_DONE", keep, "/", tot)
