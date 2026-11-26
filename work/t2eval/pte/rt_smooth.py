#!/usr/bin/env python3
"""★ 11/20 作り直した T2 の手本(retime.py → 追従つき再生で成功した本。rt/pairs.json = 元の名前 → 作り直しの out)の行動列を均す。
   きっかけ: 11/18 の点検で、作り直しは step・経路・回転は減るが行動の 3 階差分が元の 14 倍(残した区間との継ぎ目の段 + 追従の補正の揺れ)。
   oft_gpu/r3_smooth.py と同じやり方: 実際に送った行動列(out の action_0)の腕 6 次元を時間方向にガウスで均し(グリッパはそのまま)、
   追従なしで同じ課題に再生して確かめる(rt_replay.sh <名前>。成否・衝突・300 step・画像の撮り直しは普段どおり)。
   usage: rt_smooth.py make <名前> --sigma 2.5 [--stride N --offset k] [--pad 15] [--skip <済みの名前> ...]   出力 rt/<名前>/src/*.npz・<名前>.json・.txt   印 RT_SMOOTH_DONE
          rt_smooth.py cmp <名前> ...     再生の結果を 元(dgte_t2sm2)・作り直し と本ごとに対で比べる。採る本 = 成功・衝突なし・行動の 3 階差分が元以下・step が元以下
          rt_smooth.py pairs <作り直しの名前> ...   対の一覧を作る(RT_SET=t1 のとき pairs_t1.json)
          rt_smooth.py list <出力 json> <名前> ...   採る本の一覧 {元の名前: 均した out} を書く(同じ課題は先に挙げた名前を優先)"""
import argparse, glob, json, math, os, sys
from pathlib import Path
import numpy as np

R = Path("work/t2eval/pte/rt"); SET = os.environ.get("RT_SET", "t2")   # RT_SET=t1 で T1 の手本(dgte_t1sm4・対の一覧 pairs_t1.json)
ORIG = Path("work/t12demo") / SET / {"t2": "dgte_t2sm2", "t1": "dgte_t1sm4"}[SET]; PAIRS = R / ("pairs.json" if SET == "t2" else f"pairs_{SET}.json")


def a3(a):
    a = np.asarray(a, np.float64)[:, :6]
    return float(np.linalg.norm(np.diff(a, n=3, axis=0), axis=1).mean()) if len(a) >= 4 else float("nan")


def ang(a, b): return 2 * math.acos(min(1.0, abs(float((a * b).sum()))))


def M(f):
    """terms3.py と同じ項(成功した本だけ)+ 行動の 3 階差分・手先の jerk。"""
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
    r = dict(tid=m["task_id"], ok=bool(e["success"] and not e["collided"]), steps=e["steps"])
    if not r["ok"]: return r
    s = z["state_0"]; a = z["action_0"]; p = s[:, :3]; q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    g = np.sign(a[:, 6]); n = min(len(g), len(p) - 1)
    w = sorted(set([0] + [i for i in range(1, n) if g[i] != g[i - 1]] + [len(p) - 1]))
    pl = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); st = sum(np.linalg.norm(p[w[i + 1]] - p[w[i]]) for i in range(len(w) - 1))
    rl = sum(ang(q[i], q[i + 1]) for i in range(len(q) - 1))
    r.update(path=float(pl), pratio=float(pl / max(st, 1e-6)), rot=float(rl), sparc=e.get("sparc") if e.get("sparc") is not None else float("nan"), a3=a3(a),
             hj=float(np.linalg.norm(np.diff(p, n=3, axis=0), axis=1).mean() / 0.05 ** 3))
    if "joint_0" in z: r["jaj"] = float(np.abs(np.diff(z["joint_0"], 3, axis=0) / 0.05 ** 3).mean())
    return r


def pairs():
    P = json.load(open(PAIRS)); return sorted(P.items())


def rows(names):
    """名前ごとの再生の結果 → [(元の名前, 元の項, 作り直しの項, 均した項, 均した out)]。同じ元の本は先に挙げた名前で採れたものを優先。"""
    back = {Path(v).name: (k, v) for k, v in pairs()}; out = {}
    for n in names:
        for f in sorted(glob.glob(str(R / n / "out" / "*.npz"))):
            if Path(f).name not in back: continue
            k, v = back[Path(f).name]; s = M(f)
            if k in out and out[k][3].get("take"): continue
            o = M(ORIG / k); m = M(v); s["take"] = bool(s["ok"] and o["ok"] and s["a3"] <= o["a3"] and s["steps"] <= o["steps"])
            out[k] = (k, o, m, s, f)
    return list(out.values())


def main():
    cmd = sys.argv[1]
    if cmd == "make":
        ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sigma", type=float, default=2.5)
        ap.add_argument("--stride", type=int, default=1); ap.add_argument("--offset", type=int, default=0); ap.add_argument("--skip", nargs="*", default=[])
        ap.add_argument("--track", action="store_true")   # 均した行動列を、梯子の再生で実際に通った手先の列へ寄せながら再生する(json に "track"・src に state_0 と n0。PARC_REPLAY_HOLD と一緒に使う)
        ap.add_argument("--limit", type=int, default=0)
        ap.add_argument("--pad", type=int, default=0)   # 末尾に「腕の指令 0・指はそのまま」を足す(最大 N step・元の手本の長さは超えない)。均すと done が数 step 遅れて行動列が尽きる本を拾う
        a = ap.parse_args(sys.argv[2:])
        done = {k for k, o, m, s, f in rows(a.skip) if s.get("take")} if a.skip else set()
        tried = set()
        for n in a.skip: tried |= {Path(f).name for f in glob.glob(str(R / n / "out" / "*.npz"))}
        D = R / a.name; (D / "src").mkdir(parents=True, exist_ok=True)
        r = int(np.ceil(3 * a.sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / a.sigma) ** 2); k /= k.sum()

        def smooth(x):
            pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
            return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)
        rep = {}; st = []
        for i, (on, rm) in enumerate(pairs()):
            if i % a.stride != a.offset or on in done: continue
            if a.skip and Path(rm).name not in tried: continue   # σ を下げる段は、前の段で試した本のうち採れなかったものだけ
            z = np.load(rm, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
            if not e["success"] or e["collided"] or m["task_id"] in rep: continue
            act = np.asarray(z["action_0"], np.float32)
            if a.pad:   # 余白は均す前に足す(最後の指令から 0 へなだらかに落ちる)
                osteps = int(json.loads(str(np.load(ORIG / on, allow_pickle=True)["meta"]))["episodes"][0]["steps"]); npad = max(0, min(a.pad, osteps - len(act)))
                if npad: tail = np.repeat(act[-1:], npad, 0); tail[:, :6] = 0.0; act = np.concatenate([act, tail])
            sm = act.copy(); sm[:, :6] = smooth(act[:, :6].astype(np.float64)).astype(np.float32)
            dst = D / "src" / Path(rm).name
            if a.track:
                n0 = int(json.loads(str(np.load(ORIG / on, allow_pickle=True)["meta"]))["episodes"][0]["steps"]); st0 = np.asarray(z["state_0"], np.float64)[:len(sm)]
                if len(st0) < len(sm): st0 = np.concatenate([st0, np.repeat(st0[-1:], len(sm) - len(st0), 0)])
                np.savez_compressed(dst, meta=json.dumps({"task_id": m["task_id"], "smooth_of": rm, "orig": on, "sigma": a.sigma, "n0": n0}), action_0=sm, state_0=st0)
                rep[m["task_id"]] = [str(dst.resolve()), 0, "track"]
            else:
                np.savez_compressed(dst, meta=json.dumps({"task_id": m["task_id"], "smooth_of": rm, "orig": on, "sigma": a.sigma}), action_0=sm)
                rep[m["task_id"]] = [str(dst), 0]
            if a.limit and len(rep) >= a.limit: st.append((a3(np.load(ORIG / on, allow_pickle=True)["action_0"]), a3(act), a3(sm))); break
            st.append((a3(np.load(ORIG / on, allow_pickle=True)["action_0"]), a3(act), a3(sm)))
        (D / f"{a.name}.json").write_text(json.dumps(rep)); (D / f"{a.name}.txt").write_text("\n".join(rep) + "\n")
        s = np.array(st) if st else np.zeros((1, 3))
        print(f"{len(rep)} 本 → {D}/{a.name}.json σ={a.sigma}  行動の 3 階差分(中央) 元 {np.median(s[:, 0]):.5f} / 作り直し {np.median(s[:, 1]):.5f} / 均した {np.median(s[:, 2]):.5f}"
              f"  均した ≤ 元 {int((s[:, 2] <= s[:, 0]).sum())}/{len(s)}")
        print("RT_SMOOTH_DONE")
    elif cmd == "cmp":
        X = rows(sys.argv[2:]); ok = [x for x in X if x[3]["ok"]]; tk = [x for x in X if x[3].get("take")]
        print(f"再生 {len(X)} 本・成功 {len(ok)}({len(ok) / max(len(X), 1):.0%})・採る(成功 + 3 階差分が元以下) {len(tk)}({len(tk) / max(len(X), 1):.0%})")
        for lab, S in (("成功した本", ok), ("採る本", tk)):
            if not S: continue
            print(f"  {lab} {len(S)} 本の中央(元 → 作り直し → 均した):")
            for key in ("steps", "path", "pratio", "rot", "sparc", "a3", "hj", "jaj"):
                v = [[x[j].get(key, float("nan")) for j in (1, 2, 3)] for x in S]; v = np.array(v, float)
                better = int((v[:, 2] < v[:, 0]).sum()) if key != "sparc" else int((v[:, 2] > v[:, 0]).sum())
                print(f"    {key:7s} {np.nanmedian(v[:, 0]):9.4f} → {np.nanmedian(v[:, 1]):9.4f} → {np.nanmedian(v[:, 2]):9.4f}   均した/元 の中央 {np.nanmedian(v[:, 2] / v[:, 0]):.3f}  元より良い {better}/{len(S)}")
    elif cmd == "pairs":   # 作り直し(retime.py)の再生で成功した本 → {元の名前: 作り直しの out}。同じ課題は先に挙げた名前を優先
        P = {}; n = 0
        for nm in sys.argv[2:]:
            ok = {}
            for f in sorted(glob.glob(str(R / nm / "out" / "*.npz"))):
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); e = m["episodes"][0]; n += 1
                if e["success"] and not e["collided"]: ok[m["task_id"]] = f
            for f in sorted(glob.glob(str(R / nm / "src" / "*.npz"))):
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
                if m["task_id"] in ok and m["retime_of"] not in P: P[m["retime_of"]] = ok[m["task_id"]]
        PAIRS.write_text(json.dumps(P)); print(f"作り直し済み {len(P)} 本(再生 {n} 本)→ {PAIRS}")
    elif cmd == "fail":   # fail <出力 dir> <手本の dir> <作り直しの名前> ...: 挙げた名前のどれでも再生が成功しなかった元の本へのリンクを並べる(次の段の入力)
        D = Path(sys.argv[2]); S = Path(sys.argv[3]); D.mkdir(parents=True, exist_ok=True); ok = set(); n = 0
        for nm in sys.argv[4:]:
            good = {m["task_id"] for m in (json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in glob.glob(str(R / nm / "out" / "*.npz")))
                    if m["episodes"][0]["success"] and not m["episodes"][0]["collided"]}
            for f in glob.glob(str(R / nm / "src" / "*.npz")):
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
                if m["task_id"] in good: ok.add(m["retime_of"])
        for f in sorted(S.glob("*.npz")):
            if f.name not in ok and not (D / f.name).exists(): os.symlink(f.resolve(), D / f.name); n += 1
        print(f"成功 {len(ok)} 本・残り {n} 本 → {D}")
    elif cmd == "list":
        X = rows(sys.argv[3:]); T = {x[0]: x[4] for x in X if x[3].get("take")}
        Path(sys.argv[2]).write_text(json.dumps(T)); print(f"採る本 {len(T)} / 試した {len(X)} → {sys.argv[2]}")
    elif cmd == "export":   # export <出力 dir> <採る本の一覧 json>: EGL の機械で画像を撮り直すための束(Mac の再生で実際に送った行動列 + 再生用の json・txt + 元の名前との対応)
        #   RT_PAD(既定 6): 末尾に「腕の指令 0・指はそのまま」を足す。機械が違って done が数 step 遅れても再生が尽きないための余白(done で止まるので、同じ step で done なら使われない)
        D = Path(sys.argv[2]); T = json.load(open(sys.argv[3])); (D / "src").mkdir(parents=True, exist_ok=True); rep = {}; back = {}; nst = []; npad = int(os.environ.get("RT_PAD", "6"))
        for on, out in sorted(T.items()):
            z = np.load(out, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
            if not (e["success"] and not e["collided"]) or m["task_id"] in rep: continue
            dst = D / "src" / Path(out).name
            act = np.asarray(z["action_0"], np.float32); tail = np.repeat(act[-1:], npad, 0); tail[:, :6] = 0.0
            np.savez_compressed(dst, meta=json.dumps({"task_id": m["task_id"], "orig": on, "steps": e["steps"], "pad": npad}), action_0=np.concatenate([act, tail]))
            rep[m["task_id"]] = [f"src/{dst.name}", 0]; back[m["task_id"]] = on; nst.append(e["steps"])
        (D / "replay.json").write_text(json.dumps(rep)); (D / "tasks.txt").write_text("\n".join(rep) + "\n"); (D / "orig.json").write_text(json.dumps(back))
        print(f"{len(rep)} 本 → {D}(replay.json の道は束の中からの相対・step 中央 {np.median(nst) if nst else 0:.0f})")


if __name__ == "__main__":
    main()
