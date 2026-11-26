#!/usr/bin/env python3
"""10/29 暗記の判定の副指標: 学習した軌跡をどれだけそのまま再現するか(成功の天井に左右されない)。
records/2026-10-29/r3_memorization_mac.md の「副指標」。ベース S の成功が S 学習済みで 90.3% と天井に近く、
主の判定(成功の対の符号検定)は r3pa が 12 本の失敗のうち 6 本以上を直さないと p<0.05 に届かないので足した。

S 学習済みの (課題, init) ごとに、配合に入った軌跡(mix_r3pa の SELECT.json が指す action_i)と評価のロールアウト(seed 200〜)を比べる。
サーバは 1 回の推論で 50 step を実行する(n_action_steps 50)ので、最初の 50 step は同じ初期観測からの 1 回目の推論で、
違うのは flow matching のノイズ(seed)と重みだけ。
  d50 = 最初の 50 step の行動 7 次元(学習軌跡全体の次元ごとの標準偏差で割る)の差の L2 の平均。学習した軌跡が複数あれば最小
  dtw = 全体を 5 step 間引きで DTW(同じ 7 次元、経路長で割る)。学習した軌跡が複数あれば最小
  対照 = 同じ課題の別の init の学習軌跡までの d50(その init 固有の軌跡に寄ったのか、課題の平均に寄ったのかを分ける。Objects Layout は init が 1 つなので除く)
対(同じ課題・init・seed)で B の d50 が A より小さいかを符号検定(両側)。
usage: recall_seen.py [A] [B]   (既定 base r3pa60k。片方しか無ければその記述統計だけ)
"""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path("work/r3_seen")
A, B = (sys.argv[1:3] if len(sys.argv) >= 3 else ("base", "r3pa60k"))
tab = json.load(open(R / "seen_r3pa_table.json"))["rows"]
mix = R / "mix_r3pa"


def init_of(m, i, e):
    io, s0 = int(m.get("init_off") or 0), m.get("seed0")
    return io + (int(e["seed"]) - int(s0) if s0 is not None and e.get("seed") is not None else i)


# 学習した軌跡: (課題, init) → [行動列]。Objects Layout は init が 1 つなので (課題, None) に寄せる
train = defaultdict(list)
for g in json.load(open(mix / "GROUPS.json")):
    for name, idxs in json.load(open(mix / g / "SELECT.json")).items():
        z = np.load(mix / g / name, allow_pickle=True)   # 名前は課題名が途中で切れている(tid[:N]+hash)ので meta で照合する
        m = json.loads(str(z["meta"]))
        if m["task_id"] not in tab:
            continue
        for i in idxs:
            e = m["episodes"][int(i)]
            k = None if tab[m["task_id"]]["ol"] else init_of(m, int(i), e)
            train[(m["task_id"], k)].append(np.asarray(z[f"action_{i}"], dtype=np.float64))
sd = np.concatenate([a for v in train.values() for a in v]).std(0) + 1e-6


def load(tag):
    out = {}
    for f in glob.glob(str(R / "eval" / tag / "*.npz")):
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        io, s0 = int(m.get("init_off") or 0), int(m["seed0"])
        for j, e in enumerate(m["episodes"]):
            out[(m["task_id"], io + int(e["seed"]) - s0, int(e["seed"]))] = (np.asarray(z[f"action_{j}"], dtype=np.float64), e)
    return out


def d50(a, b):
    n = min(50, len(a), len(b))
    return float(np.linalg.norm((a[:n] - b[:n]) / sd, axis=1).mean())


def dtw(a, b, step=5):
    x, y = a[::step] / sd, b[::step] / sd
    c = np.linalg.norm(x[:, None] - y[None], axis=2)
    D = np.full((len(x) + 1, len(y) + 1), np.inf); D[0, 0] = 0
    L = np.zeros_like(D)
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            k = int(np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])))
            pi, pj = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            D[i, j] = c[i - 1, j - 1] + D[pi, pj]; L[i, j] = L[pi, pj] + 1
    return float(D[-1, -1] / L[-1, -1])


def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def measures(roll):
    """S 学習済みの (課題, init, seed) → (d50, dtw, 対照 d50, 成功)"""
    out = {}
    for (tid, ini, seed), (a, e) in roll.items():
        t = tab[tid]
        own = train.get((tid, None)) if t["ol"] else (train.get((tid, ini)) if ini in t["trained_inits"] else None)
        if not own:
            continue
        other = [] if t["ol"] else [x for (tt, k), v in train.items() if tt == tid and k != ini for x in v]
        ok = bool(e.get("success")) and not e.get("collided")
        out[(tid, ini, seed)] = (min(d50(a, b) for b in own), min(dtw(a, b) for b in own),
                                 min((d50(a, b) for b in other), default=float("nan")), ok, t["cat"])
    return out


ma = measures(load(f"{A}_S"))
mb = measures(load(f"{B}_S")) if glob.glob(str(R / "eval" / f"{B}_S" / "*.npz")) else {}
print(f"== 学習した軌跡の再現(S 学習済み、(課題, init) の学習軌跡 {sum(len(v) for v in train.values())} 本)")


def desc(ms, nm):
    if not ms: return
    v = np.array([x[:3] for x in ms.values()])
    print(f"  {nm:<8} 本数 {len(ms):>3} | d50 中央 {np.median(v[:, 0]):.3f} | dtw 中央 {np.median(v[:, 1]):.3f}"
          f" | 対照(別 init の軌跡まで)d50 中央 {np.nanmedian(v[:, 2]):.3f}")


desc(ma, A); desc(mb, B)
ks = sorted(set(ma) & set(mb))
if ks:
    for j, nm in ((0, "d50"), (1, "dtw")):
        w = sum(mb[k][j] < ma[k][j] for k in ks); l = sum(mb[k][j] > ma[k][j] for k in ks)
        r = np.median([mb[k][j] / ma[k][j] for k in ks])
        print(f"  対 {len(ks)}: {B} が学習軌跡に近い {w}・遠い {l}(p={sign_p(w, l):.3g})・{nm} の比の中央 ×{r:.3f}")
    nown = [k for k in ks if not math.isnan(ma[k][2]) and not math.isnan(mb[k][2])]
    if nown:   # 自分の init の軌跡への寄り − 別 init の軌跡への寄り(負 = その init 固有の軌跡に寄った)
        sp = [(mb[k][0] - ma[k][0]) - (mb[k][2] - ma[k][2]) for k in nown]
        w = sum(x < 0 for x in sp); l = sum(x > 0 for x in sp)
        print(f"  固有性(Objects Layout 以外 {len(nown)} 対): 自分の init の軌跡への寄りが別 init より大きい {w}・小さい {l}(p={sign_p(w, l):.3g})")
    print("  カテゴリ別 d50: 近い/遠い")
    for c in sorted({ma[k][4] for k in ks}):
        kk = [k for k in ks if ma[k][4] == c]
        print(f"    {c[:20]:<20} {sum(mb[k][0] < ma[k][0] for k in kk)}/{sum(mb[k][0] > ma[k][0] for k in kk)}")
