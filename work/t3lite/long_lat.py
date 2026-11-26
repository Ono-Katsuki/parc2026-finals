"""★ 11/21 成功した本のうち長い本(既定 180 step 以上)が、どの区間で step を使っているかを 1 本ずつ出す(軽い CPU だけ)。
   区間の定義は grasp_lat.py と同じ(寄せ / 掴み / 運び / 離し)。加えて: 閉じる指令の回数(掴み直し)、最初の閉じる指令 c0 と「最後の掴み」の閉じる指令 cL(最後に開く前の閉じ始め)、
   cL より前の step(= やり直しに使った分を含む寄せ)、運びの中の 0.3cm/step 未満、最後に開いてから終わりまで。
   LB の点は成功した本の step でほぼ決まる(1 本 = 0.675 − 0.0022 × step)ので、長い本を普通の長さにできれば 1 本あたりの値が大きい。
   usage: long_lat.py <置き場> [<置き場> ...] [--long 180]"""
import glob, json, os, sys
import numpy as np

A = sys.argv[1:]; L = 180
if "--long" in A: i = A.index("--long"); L = int(A[i + 1]); A = A[:i] + A[i + 2:]


def load(f):
    z = np.load(f, allow_pickle=True)
    if "traj" in z.files:
        m = json.loads(str(z["meta"])) if z["meta"].dtype.kind in "US" else z["meta"].item(); T = z["traj"]
        return bool(m["done"]) and not bool(m["collided"]), T[:, :3].astype(float), T[:, 20] > 0
    m = z["meta"].item() if z["meta"].dtype == object else json.loads(str(z["meta"])); e = m["episodes"][0]
    return bool(e["success"]) and not bool(e.get("collided", False)), np.asarray(z["state_0"], float)[:, :3], np.asarray(z["action_0"], float)[:, 6] > 0


rows = []
for d in A:
    for f in sorted(glob.glob(d + "/*.npz")):
        try: ok, p, g = load(f)
        except Exception as ex: print("読めない", f, ex); continue
        if not ok or not g.any(): continue
        n = min(len(p) - 1, len(g)); v = np.linalg.norm(np.diff(p, axis=0), axis=1)[:n]; dz = np.diff(p[:, 2])[:n]; g = g[:n]
        gi = g.astype(int); on = [t + 1 for t in np.where(np.diff(gi) == 1)[0]]; off = [t + 1 for t in np.where(np.diff(gi) == -1)[0]]
        if g[0]: on = [0] + on
        c0 = on[0]; o1 = off[-1] if off and off[-1] > on[-1] else n; cL = max([t for t in on if t < o1] or [c0])
        up = [t for t in range(cL, n - 1) if dz[t] > .002 and dz[t + 1] > .002]; lf = up[0] if up else n
        rows.append(dict(f=os.path.basename(d)[:14] + "/" + os.path.basename(f)[:70], n=n, ncl=len(on), c0=c0, cL=cL, grasp=lf - cL, carry=max(0, o1 - lf), rel=n - o1,
                         s3pre=int((v[:cL] < .003).sum()), s3car=int((v[lf:o1] < .003).sum()), s3rel=int((v[o1:] < .003).sum())))
if not rows: sys.exit("成功の本が無い")
ns = np.array([r["n"] for r in rows])
print(f"成功 {len(rows)} 本: step 中央 {np.median(ns):.0f}・25% {np.percentile(ns, 25):.0f}・75% {np.percentile(ns, 75):.0f}・90% {np.percentile(ns, 90):.0f}・最大 {ns.max()}  {L} 以上 {int((ns >= L).sum())} 本・150 以上 {int((ns >= 150).sum())} 本")
for nm, sel in ((f"{L} 未満", [r for r in rows if r["n"] < L]), (f"{L} 以上", [r for r in rows if r["n"] >= L])):
    if not sel: continue
    md = lambda k: float(np.median([r[k] for r in sel]))
    print(f"== {nm} {len(sel)} 本: step {md('n'):.0f}・閉じる指令 {md('ncl'):.0f} 回・最後の掴みの閉じ始めまで {md('cL'):.0f}(うち 0.3cm 未満 {md('s3pre'):.0f})・掴み {md('grasp'):.0f}・運び {md('carry'):.0f}(0.3cm 未満 {md('s3car'):.0f})・離してから {md('rel'):.0f}(0.3cm 未満 {md('s3rel'):.0f})")
print(f"-- {L} 以上の本(1 本ずつ): step / 閉じる回数 / 最初の閉じ c0 / 最後の掴みの閉じ cL / 掴み / 運び(止まり)/ 離してから(止まり)")
for r in sorted(rows, key=lambda r: -r["n"]):
    if r["n"] >= L: print(f"  {r['n']:3d} / {r['ncl']} / {r['c0']:3d} / {r['cL']:3d}(止まり {r['s3pre']:3d})/ {r['grasp']:3d} / {r['carry']:3d}({r['s3car']:3d})/ {r['rel']:3d}({r['s3rel']:3d})  {r['f']}")
print("LONG_LAT_DONE")
