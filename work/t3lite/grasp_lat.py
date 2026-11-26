"""★ 11/21 成功した本で「止まっている step」がどの区間にあるかを、T3(PARC_T3_TRAJ の npz)と T1/T2 の π(collect_dpo の npz)で同じ定義で数える(軽い CPU だけ)。
   区間: 寄せ = 最初に閉じる指令 c0 より前 / 掴み = c0 から手先が上がり始めるまで(上向き 0.2cm/step 以上が 2 step 続く最初)/ 運び = 上がり始めから最後に開く指令 o1 まで / 離し = o1 から終わりまで。
   数えるもの: 区間の長さ、区間の中の 0.1cm/step 未満・0.3cm/step 未満の step、寄せの最後のしっぽ(c0 の位置から 2cm 以内に入ってから c0 まで)。指の切り替えが 2 回(閉じる → 開く)の本と、それより多い本を分ける。
   usage: grasp_lat.py <置き場> [<置き場> ...]"""
import glob, json, sys
import numpy as np


def load(f):
    z = np.load(f, allow_pickle=True)
    if "traj" in z.files:
        m = json.loads(str(z["meta"])) if z["meta"].dtype.kind in "US" else z["meta"].item(); T = z["traj"]
        return bool(m["done"]) and not bool(m["collided"]), T[:, :3].astype(float), T[:, 20] > 0
    m = z["meta"].item() if z["meta"].dtype == object else json.loads(str(z["meta"])); e = m["episodes"][0]
    return bool(e["success"]) and not bool(e.get("collided", False)), np.asarray(z["state_0"], float)[:, :3], np.asarray(z["action_0"], float)[:, 6] > 0


rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        try: ok, p, g = load(f)
        except Exception as ex: print("読めない", f, ex); continue
        if not ok or not g.any(): continue
        n = min(len(p) - 1, len(g)); v = np.linalg.norm(np.diff(p, axis=0), axis=1)[:n]; dz = np.diff(p[:, 2])[:n]; g = g[:n]
        c0 = int(np.argmax(g)); tog = int((np.diff(g.astype(int)) != 0).sum()); o1 = n - int(np.argmax(g[::-1]))   # o1 = 最後に閉じていた step の次
        up = [t for t in range(c0, n - 1) if dz[t] > .002 and dz[t + 1] > .002]; lf = up[0] if up else n
        near = np.linalg.norm(p[:n] - p[c0], axis=1) < .02; tail = c0 - int(np.argmax(near)) if near[:c0 + 1].any() else 0
        seg = {"寄せ": (0, c0), "掴み": (c0, lf), "運び": (lf, max(lf, o1)), "離し": (max(lf, o1), n)}
        r = dict(n=n, tog=tog, tail=tail)
        for k, (a, b) in seg.items(): r[k] = b - a; r[k + "1"] = int((v[a:b] < .001).sum()); r[k + "3"] = int((v[a:b] < .003).sum())
        rows.append(r)
if not rows: sys.exit("成功の本が無い")
for nm, sel in (("全部", rows), ("指 2 回以下", [r for r in rows if r["tog"] <= 2]), ("指 3 回以上", [r for r in rows if r["tog"] > 2])):
    if not sel: continue
    md = lambda k: float(np.median([r[k] for r in sel])); mn = lambda k: float(np.mean([r[k] for r in sel]))
    print(f"== {nm}: {len(sel)} 本  step 中央 {md('n'):.0f}(平均 {mn('n'):.1f})・指の切り替え 中央 {md('tog'):.0f}・寄せのしっぽ(2cm 以内 → 閉じる指令)中央 {md('tail'):.0f}(平均 {mn('tail'):.1f})")
    for k in ("寄せ", "掴み", "運び", "離し"):
        print(f"   {k}: 長さ 中央 {md(k):5.0f}(平均 {mn(k):6.1f})  0.1cm 未満 中央 {md(k + '1'):4.0f}(平均 {mn(k + '1'):5.1f})  0.3cm 未満 中央 {md(k + '3'):4.0f}(平均 {mn(k + '3'):5.1f})")
print("GRASP_LAT_DONE")
