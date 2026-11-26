"""最初の閉じの step の様子を回ごとに並べる(記録の読みだけ): 閉じた理由(浮きの読み lf / 指の読み hf / どちらでもない = 頭が自分で閉じた)、手の高さ − 本当の物の高さ、止まっていたか。
   usage: first_close.py <fxh/rq_<版>_<組>_<k>> ...   環境変数 ONLY=fail で失敗の回だけ"""
import sys, json, os, numpy as np
for f in sys.argv[1:]:
    R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", [])); E = []
    for l in open(f + ".dbg.jsonl"):
        if not l.startswith("{"): continue
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    print(f.split("/")[-1])
    for i, (r, e) in enumerate(zip(R, E)):
        ok = bool(r["done"]) and not r["collided"]; s = "ok" if ok else ("衝" if r["collided"] else "--")
        if os.environ.get("ONLY") == "fail" and ok: continue
        o0 = np.array(r.get("obj0", [np.nan] * 3), float); k = next((j for j in range(1, len(e)) if e[j - 1]["g"] < 0 < e[j]["g"]), None)
        t = f"  {i:2d} {str(r.get('task', '?'))[:2]}{str(r.get('task', '?'))[10:40]:30s} {s} s{int(r.get('steps', 0)):3d} | "
        if k is None: print(t + "閉じなし  手の最低 − 物 %+.1fcm" % (100 * (min(y['e'][2] for y in e) - o0[2]))); continue
        y = e[k]; why = "浮き" if (y["lf"] > 0 and not y["hf"]) else ("指" if y["hf"] else "頭")
        dzs = [abs(e[j]["e"][2] - e[j - 1]["e"][2]) for j in range(max(1, k - 3), k + 1)]
        print(t + f"最初の閉じ t{y['t']:3d} 理由 {why} lf {y['lf']:+5.1f} w {y['w']:.4f} | 手 − 本当の物 xy {100 * np.linalg.norm(np.array(y['e'][:2]) - o0[:2]):4.1f}cm 高さ {100 * (y['e'][2] - o0[2]):+5.1f}cm・読みの r0 高さ {100 * y['r0'][2]:+5.1f} | 直前 4 step の上下 {1000 * max(dzs):.1f}mm | 閉じ {sum(1 for a, b in zip(e, e[1:]) if a['g'] < 0 < b['g'])} 回 聞き直し {e[-1]['nrq']}")
