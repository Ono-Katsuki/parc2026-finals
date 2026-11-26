"""★ 11/21 成功した本ごとに: 掴んだ高さ(最初に閉じる指令の step の手先 z)・離した高さ・最後の降下が遅くなり始めた高さ(下向きの指令が初めて 0.12 を割った step)・その後離すまでの step。
   usage: rel_height.py <部分文字列> <tj dir> [...]"""
import numpy as np, json, glob, sys
for d in sys.argv[2:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        if sys.argv[1] not in f: continue
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, a = T[:, :3], T[:, 14:21]; g = a[:, 6] > 0
        if not g.any(): continue
        c0 = int(np.argmax(g)); o1 = len(g) - int(np.argmax(g[::-1])); o1 = min(o1, len(g) - 1)
        k = o1
        while k > c0 and a[k, 2] > -0.12: k -= 1   # 離す所から戻って、下向きの指令が 0.12 以上だった最後の step
        print(f"{d.split('/')[-1][5:-3]:5s} {m['task'][:54]:54s} ep{m['ep']} {'○' if m['done'] and not m['collided'] else '×'} 全 {m['steps']:3d}  掴む z {p[c0, 2] * 100:5.1f}(step {c0})  速い降下の終わり z {p[k, 2] * 100:5.1f}(step {k})  離す z {p[o1, 2] * 100:5.1f}(step {o1})  遅い区間 {o1 - k:3d} step・{(p[k, 2] - p[o1, 2]) * 100:4.1f} cm")
