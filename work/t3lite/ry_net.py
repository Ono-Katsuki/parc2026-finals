#!/usr/bin/env python3
"""★ 11/22 縁をつまむ物の「手首を回してつまむか・つまむ側・寄せ」の網(引き出しの中の椀用)。サーバ側は work/t3lite/ry3_patch.py。
   動機: 開いた引き出しの中の椀は、指を y に閉じる今の縁つまみだと外側の指が引き出しの前板・取っ手か戸棚に載って降り切れない(d951・dcl 0/24)。
        手首を 90 度回して指を引き出しの幅の向きに閉じると掴める(外から向きを与えた測定版 ry_patch.py / ry2_patch.py: dcl 16〜18/24・衝突 0)。
        その向き・つまむ側・寄せを外から与えず、種類の網(kind_net.py)と同じ形の学習した網が最初の絵から出す形にする。
   入力は種類の網と同じ(t=0 の正面の絵の DINO 格子 + 掴む点の見当)。
   出力 = [回してつまむ(ロジット), つまむ側(ロジット。+ = 指の閉じる向き fa の正の側に手 = yaw 90 なら世界の −x の側), 手首の yaw/90 度, 椀の中心から手の中心まで/0.1m, 指と直角のずらし/0.1m]。
   ラベルは sim の本当の配置から規則で作る(Qwen の答えは使わない):
     回す = 椀が開いた上段の引き出しの中(--top の値)/ 開いた下段の引き出しの中(--bot の値)。ほかは全部「回さない」(reset の乱数で戸棚が動いて椀が弾き出された絵も、椀が引き出しの中に無いので「回さない」)。
     つまむ側 = 椀が引き出しの幅の中心(戸棚の x・公称 −0.002。reset の乱数で ±0.65cm 揺れる)より +x にあれば +(手は −x の側 = 広い側)、−x にあれば −。
              中心から --band(既定 1cm)以内は、どちらの側でも掴めるので側の損失を掛けない(掃引 drw_sweep.py: 壁に近い側の指が側板に載って降り切れないのは、椀が壁へ 2cm 以上寄ったとき)。
   学習の絵: 新しく撮った引き出しの中の椀(c7_drw・全重ね・物差しと別の配置)+ 全重ねの既存の絵(c7_all・gt_view3)+ 種類の網と同じ置き場(回さない側の例)。
   検証: 物差しの配置の全重ね(c7_drw_ho = 回す側・c7_ho = c951/u951 の配置。回さない側が 1 枚でも「回す」になると既存の成功を壊す)。
   usage: ry_net.py --out kindd/ry1.pt [--top 1.0,0.32,0.0] [--bot 1.0,0.26,-0.2] [--per 1200]   印 RY_NET_DONE"""
import argparse, glob, json, sys, os, collections
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_net import Enc, GMU, GSD
TOPS = ("KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it", "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet", "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet")
BOT = "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet"
XC = -0.002   # 引き出しの幅の中心(戸棚の x の公称。4 場面とも同じ・reset の乱数で −0.0065〜+0.0059)
class RyNet(nn.Module):   # kind_net.py KindNet と同じ形で出力 5 個
    def __init__(s, d=32, w=48, p=.2):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 5))
    def forward(s, f, g):
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
def kind(task, name, p):   # 本当の配置 → 0 回さない / 1 開いた上段の引き出しの中の椀 / 2 開いた下段の引き出しの中の椀
    if "bowl" not in name.lower(): return 0
    if any(s in task for s in TOPS) and 1.04 <= p[2] <= 1.09 and 0.07 <= abs(p[1]) <= 0.23 and abs(p[0] - XC) <= 0.06: return 1   # 上段の中 = 底が z 1.063(閉じた版は天板の上 1.13、作り損ねの init は机の上 0.90)。xy は引き出しの中
    if BOT in task and 0.915 <= p[2] <= 0.955 and 0.09 <= abs(p[1]) <= 0.21 and abs(p[0] - XC) <= 0.06: return 2   # 下段の中で、引き出しが開いている(閉じた版は |y| 0.25〜0.33)
    return 0
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=1200); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--noise", type=float, default=.03); ap.add_argument("--ref", default="work/t3sub_kzs15fdcgs/model_weights/yaw.pt")   # サーバが種類の網に使う射影(yaw.pt の P・pmu・sc・G)と同じ物
    ap.add_argument("--top", default="1.0,0.32,0.0"); ap.add_argument("--bot", default="1.0,0.26,-0.2"); ap.add_argument("--band", type=float, default=.01); ap.add_argument("--pw", type=float, default=20.0); ap.add_argument("--extra", default=""); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    TG = {1: [float(v) for v in a.top.split(",")], 2: [float(v) for v in a.bot.split(",")]}
    dev = "cuda" if torch.cuda.is_available() else "mps"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); enc = Enc(a.ref, dev)
    RIM = lambda n: ("bowl" in n or "plate" in n or "mug" in n)   # 種類の網が「縁の型」と言う物(kind_net.py label と同じ)。サーバはこの型のときだけこの網を見る
    def load(dirs, per):
        I, P, K, N = [], [], [], []
        for d in dirs:
            fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); fs = [fs[i] for i in rng.permutation(len(fs))[:per]]
            for f in fs:
                try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); p = m["world"]["obj"]; n = m["obj_name"]
                except Exception: continue
                if not n or p is None: continue
                I.append(z["image"]); P.append(p); K.append(kind(m.get("task", os.path.basename(f)), n, p)); N.append((d, m.get("task", "?")[:50], n.lower()))
        I = np.stack(I); F = torch.cat([enc(I[k:k + 32]).cpu().half() for k in range(0, len(I), 32)]); P = np.asarray(P, np.float32); K = np.asarray(K)
        return F, P, K, N
    side_of = lambda P, K: np.where(K > 0, np.where(P[:, 0] - XC > a.band, 1, np.where(P[:, 0] - XC < -a.band, -1, 0)), 0)   # +1 = 手は −x の側 / −1 = 手は +x の側 / 0 = 決めない
    ALLS = ["c7_drw", "c7_all", "gt_view3"] + [d for d in a.extra.split(",") if d]   # --extra = 追加の全重ねの絵の置き場(c7_drw2 など)
    OLD = ["gt_view", "gt_view2", "gt_pool", "gt_cover", "gt_t3d", "gt_train", "gt_cad", "gt_off", "gt_view_nz"]
    A = load([d for d in ALLS if os.path.isdir(f"work/t3lite/{d}")], 10 ** 6); B = load([d for d in OLD if os.path.isdir(f"work/t3lite/{d}")], a.per)
    F = torch.cat([A[0], B[0]]); P = np.concatenate([A[1], B[1]]); K = np.concatenate([A[2], B[2]]); NM = A[3] + B[3]; n = len(F); SD = side_of(P, K)
    VA = {d: load([d], 10 ** 6) for d in ["c7_drw_ho", "c7_ho", "gt_u40", "gt_view_ho"] if os.path.isdir(f"work/t3lite/{d}")}
    print("学習", n, "枚 | 上段の中", int((K == 1).sum()), "下段の中", int((K == 2).sum()), "回さない", int((K == 0).sum()), "| うち縁の型(椀・皿・マグ)の回さない", sum(1 for k, t in zip(K, NM) if k == 0 and RIM(t[2])),
          "| 側 +", int((SD > 0).sum()), "側 −", int((SD < 0).sum()), "決めない", int(((SD == 0) & (K > 0)).sum()), "| 引き出しの課題なのに椀が中に無い絵(弾き出された・閉じた版など)", sum(1 for k, t in zip(K, NM) if k == 0 and "bowl" in t[2] and (any(s in t[1] for s in [x[:50 - 2] for x in TOPS]) or BOT[:48] in t[1])), flush=True)
    for d, v in VA.items(): print("  検証", d, len(v[0]), "枚 上段", int((v[2] == 1).sum()), "下段", int((v[2] == 2).sum()), flush=True)
    Y = torch.zeros(n, 5); Y[:, 0] = torch.as_tensor(K > 0).float(); Y[:, 1] = torch.as_tensor(SD > 0).float(); SW = torch.as_tensor(SD != 0).float()
    for k, t in TG.items(): Y[torch.as_tensor(K == k), 2:] = torch.tensor(t)
    npos = float((K > 0).sum()); pw = torch.tensor(min(a.pw, (n - npos) / max(1.0, npos)), device=dev)   # --pw = 正例の重みの上限(小さいほど「回す」を出しにくい = 取りこぼしは増えるが誤って回す回が減る)
    m = RyNet(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): y = torch.cat([m(v[0][k:k + 256].float().to(dev), g_of(v[1][k:k + 256], s)).cpu() for k in range(0, len(v[0]), 256)]).numpy()
        m.train(); k = v[2]; on = y[:, 0] > 0; rim = np.array([RIM(t[2]) for t in v[3]]); sd = side_of(v[1], k)
        fp = [v[3][i][1] for i in np.where(on & (k == 0))[0]]; fn = [v[3][i][1] for i in np.where(~on & (k > 0))[0]]
        tg = np.array([TG.get(int(c), [0, 0, 0]) for c in k]); er = np.abs(y[:, 2:] - tg)[(k > 0) & on]; sm = (sd != 0); sok = ((y[:, 1] > 0) == (sd > 0))[sm]
        far = (k > 0) & (np.abs(v[1][:, 0] - XC) > 0.02); sfar = ((y[:, 1] > 0) == (v[1][:, 0] - XC > 0))[far]   # 壁へ 2cm 以上寄った椀(側を間違えると掴めない)
        mg = (y[:, 0][(k == 0) & rim].max() if ((k == 0) & rim).any() else float("nan"), y[:, 0][k > 0].min() if (k > 0).any() else float("nan"))
        return ("回す側 %d 枚で見落とし %d | 回さない側 %d 枚(縁の型 %d)で誤って回す %d(縁の型 %d) | ロジット: 回さない縁の型の最大 %+.1f・回す側の最小 %+.1f | 側: 決めた %d 枚で違い %d・壁へ 2cm 以上の %d 枚で違い %d | 値のずれの最大 yaw %.1f 度 寄せ %.2fcm 直角 %.2fcm"
                % (int((k > 0).sum()), len(fn), int((k == 0).sum()), int(((k == 0) & rim).sum()), len(fp), int((on & (k == 0) & rim).sum()), mg[0], mg[1], int(sm.sum()), int((~sok).sum()), int(far.sum()), int((~sfar).sum()), *((er.max(0) * np.array([90, 10, 10])) if len(er) else (0, 0, 0)))), fp, fn
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; y = m(F[b].float().to(dev), g_of(P[b], a.noise)); t = Y[b].to(dev); pos = t[:, 0] > 0; sw = SW[b].to(dev)
            loss = nn.functional.binary_cross_entropy_with_logits(y[:, 0], t[:, 0], pos_weight=pw)
            if bool(pos.any()): loss = loss + nn.functional.smooth_l1_loss(y[pos][:, 2:].contiguous(), t[pos][:, 2:].contiguous(), beta=.05) * 4
            if float(sw.sum()) > 0: loss = loss + (nn.functional.binary_cross_entropy_with_logits(y[:, 1], t[:, 1], reduction="none") * sw).sum() / sw.sum() * min(1.0, float(sw.sum()) / 4)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 20 == 19 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f}", flush=True)
    for d, v in VA.items():
        for s in (.0, .03, .06):
            r, fp, fn = ev(v, s); print(d, "見当のずれ %dcm:" % (s * 100), r, "| 誤って回す", dict(collections.Counter(fp).most_common(4)), "見落とし", dict(collections.Counter(fn).most_common(4)), flush=True)
    r, fp, fn = ev((F, P, K, NM), a.noise); print("学習の絵 見当のずれ %dcm:" % (a.noise * 100), r, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "top": TG[1], "bot": TG[2], "xc": XC, "band": a.band}, a.out); print("RY_NET_DONE", flush=True)
