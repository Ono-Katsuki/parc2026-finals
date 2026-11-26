#!/usr/bin/env python3
"""★ 11/06 超ミニの頭 v3: 補正器(手首と正面 → 物の今の位置・置き場所・持ち上がったか)の出力を見る頭を DAgger で学ぶ。絶対座標は見せない。先生の答えは本当の位置から(データ生成専用)。段取りの切り替えは頭が学ぶ。
   usage: mini3.py teach --ref R --out D --eps 6 --seed S --shard k/n [--head H --beta .3]
          mini3.py train --data D1,D2 --head H --epochs 60
          mini3.py eval --ref R --head H [--qwen-json J | --goal-noise σ] --shard k/3 --out J"""
import argparse, json, os, random, re, sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M; import refine_train as RT; sys.argv = _av
import numpy as np, torch
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
def guard():
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
NROT = bool(os.environ.get("NROT")); ROT = [0.0, None]   # ★ 11/12 [手先の yaw(開始時から、度), 開始時の手先の四元数]。mini4 が毎 step 入れる
class Sense:   # 補正器 1 枚ぶん(★ 11/07 DINO のパッチ特徴の上の版。P があれば DINO を通す)
    def __init__(s, path):
        H = torch.load(path, weights_only=False, map_location="cpu"); s.mu = torch.as_tensor(H["mu"], device=DEV); s.sd = torch.as_tensor(H["sd"], device=DEV); s.dino = "P" in H; s.res = bool(H.get("residual"))
        if s.dino:
            import refine_dino as RD
            from transformers import AutoModel
            s.d = AutoModel.from_pretrained("facebook/dinov2-small").to(DEV).eval(); s.P = torch.as_tensor(H["P"], device=DEV); s.pmu = torch.as_tensor(H["pmu"], device=DEV); s.sc = float(H["sc"]); s.G = int(H["G"]); s.m = RD.DRef(int(H["d"]), p=0.0, G=s.G).to(DEV).eval()
            s.MEAN = torch.tensor([.485, .456, .406], device=DEV)[None, :, None, None]; s.STD = torch.tensor([.229, .224, .225], device=DEV)[None, :, None, None]
        else: s.m = RT.Refiner(H["width"]).to(DEV).eval()
        s.m.load_state_dict(H["net"]); s.near = None; s.nearp = None
        if os.environ.get("NEAR_PLACE"):
            import near_ref_net as NR
            N = torch.load(os.environ["NEAR_PLACE"], weights_only=False, map_location="cpu"); s.nearp = NR.NRef(int(N["d"]), G=int(N["G"]), p=0.0).to(DEV).eval(); s.nearp.load_state_dict(N["net"]); s.npN = N
            s.pP = torch.as_tensor(N["P"], device=DEV); s.ppmu = torch.as_tensor(N["pmu"], device=DEV); s.pmu_ = torch.as_tensor(N["mu"], dtype=torch.float32, device=DEV); s.psd_ = torch.as_tensor(N["sd"], dtype=torch.float32, device=DEV)
        if os.environ.get("NEAR"):   # ★ 11/08 近距離の補正器を常に後ろに重ねる(切り替えなし)
            import near_ref_net as NR
            N = torch.load(os.environ["NEAR"], weights_only=False, map_location="cpu"); s.near = NR.NRef(int(N["d"]), G=int(N["G"]), p=0.0).to(DEV).eval(); s.near.load_state_dict(N["net"]); s.nN = N
            s.nP = torch.as_tensor(N["P"], device=DEV); s.npmu = torch.as_tensor(N["pmu"], device=DEV); s.nmu = torch.as_tensor(N["mu"], dtype=torch.float32, device=DEV); s.nsd = torch.as_tensor(N["sd"], dtype=torch.float32, device=DEV)
        s.near2 = None
        if os.environ.get("NEAR2"):   # ★ 11/09 2 段目の近距離補正器(near3 で大きなずれ → near1 で最後の数 mm)。常に通す
            import near_ref_net as NR
            N2 = torch.load(os.environ["NEAR2"], weights_only=False, map_location="cpu"); s.near2 = NR.NRef(int(N2["d"]), G=int(N2["G"]), p=0.0).to(DEV).eval(); s.near2.load_state_dict(N2["net"]); s.n2 = N2
            s.n2P = torch.as_tensor(N2["P"], device=DEV); s.n2pmu = torch.as_tensor(N2["pmu"], device=DEV); s.n2mu = torch.as_tensor(N2["mu"], dtype=torch.float32, device=DEV); s.n2sd = torch.as_tensor(N2["sd"], dtype=torch.float32, device=DEV)
    def __call__(s, o, prior):
        st = M.rawstate(o).astype(np.float32)[None]; c = (torch.as_tensor(RT.cond(st, prior[None]), device=DEV) - s.mu) / s.sd; im = lambda k: torch.as_tensor(np.ascontiguousarray(o[k]), device=DEV).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            f, w = im("agentview_image"), im("robot0_eye_in_hand_image")
            if s.dino:
                x = torch.cat([f, w]); x = (torch.nn.functional.interpolate(x, size=(s.G * 14, s.G * 14), mode="bilinear", align_corners=False) - s.MEAN) / s.STD; h = (s.d(pixel_values=x).last_hidden_state[:, 1:] - s.pmu) @ s.P.T; h = h.reshape(2, s.G, s.G, -1).permute(0, 3, 1, 2) / s.sc; f, w = h[:1], h[1:]
            y = s.m(f, w, c)[0].cpu().numpy()
        if s.res: y[:6] += RT.cond(st, prior[None])[0, 8:14]   # ★ 11/07 答えは見当からの差
        DC = float(os.environ.get("DREF_CLIP", 0))   # ★ 11/09 遠くの補正器(dref4)だけ Qwen の見当から ±DC に留め、近距離の補正器(near1)は自由に直す(棚の上で dref4 が水平 12cm・高さ 19cm 壊した)
        if DC and y[6] <= 0: c0 = RT.cond(st, prior[None])[0, 8:11]; y[:3] = c0 + np.clip(y[:3] - c0, -DC * 10, DC * 10)   # ★ 11/09 訂正: y は 10 倍の単位・持ち上げた後は留めない(持った物の位置が元の場所に貼りつき 0/80 だった)
        PC = float(os.environ.get("PLACE_CLIP", 0))   # ★ 11/10 置き場所は Qwen の見当から ±PC に留める(置き場は机の上の見えない領域が多く、言葉を見ない補正器は見慣れた場所へ引く: SCENE10 0.9→6.6cm)
        if PC: c1 = RT.cond(st, prior[None])[0, 11:14]; y[3:6] = c1 + np.clip(y[3:6] - c1, -PC * 10, PC * 10)
        if s.nearp is not None:   # ★ 11/08 置き場所側の近距離補正器(持っている間の手首)。常に通す
            G = int(s.npN["G"]); x = (torch.nn.functional.interpolate(im("robot0_eye_in_hand_image"), size=(G * 14, G * 14), mode="bilinear", align_corners=False) - s.MEAN) / s.STD
            with torch.no_grad():
                h = ((s.d(pixel_values=x).last_hidden_state[:, 1:] - s.ppmu) @ s.pP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / float(s.npN["sc"]); pr = torch.as_tensor(y[None, 3:6], device=DEV)
                y[3:6] = (s.nearp(h, torch.cat([(torch.as_tensor(st, device=DEV) - s.pmu_) / s.psd_, pr], 1)) + pr)[0].cpu().numpy()
        s.dbg = y[:3].copy() / 10   # 測定専用: 近距離の補正器を通す前の読み(手先からの差)
        if s.near is not None:
            G = int(s.nN["G"]); x = (torch.nn.functional.interpolate(im("robot0_eye_in_hand_image"), size=(G * 14, G * 14), mode="bilinear", align_corners=False) - s.MEAN) / s.STD
            with torch.no_grad():
                h = ((s.d(pixel_values=x).last_hidden_state[:, 1:] - s.npmu) @ s.nP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / float(s.nN["sc"]); pr = torch.as_tensor(y[None, :3], device=DEV)
                if NROT and ROT[1] is not None:   # ★ 11/12 手先を yaw だけ回したとき: 手首の絵は手先の座標のまま → 見当を手先の座標へ回し(−θ)、状態の向きは開始時のものを渡し、答えを世界へ回し戻す(+θ)。回さなければ恒等
                    t_ = np.radians(ROT[0]); c_, s_ = float(np.cos(t_)), float(np.sin(t_)); p0 = y[:3].copy(); p0[0], p0[1] = c_ * y[0] + s_ * y[1], -s_ * y[0] + c_ * y[1]; pr = torch.as_tensor(p0[None], device=DEV)
                    stn = M.rawstate({"robot0_eef_pos": o["robot0_eef_pos"], "robot0_eef_quat": ROT[1], "robot0_gripper_qpos": o["robot0_gripper_qpos"]}).astype(np.float32)[None]
                    q_ = (s.near(h, torch.cat([(torch.as_tensor(stn, device=DEV) - s.nmu) / s.nsd, pr], 1)) + pr)[0].cpu().numpy(); y[0], y[1], y[2] = c_ * q_[0] - s_ * q_[1], s_ * q_[0] + c_ * q_[1], q_[2]
                else: y[:3] = (s.near(h, torch.cat([(torch.as_tensor(st, device=DEV) - s.nmu) / s.nsd, pr], 1)) + pr)[0].cpu().numpy()
        if s.near2 is not None:
            G = int(s.n2["G"]); x = (torch.nn.functional.interpolate(im("robot0_eye_in_hand_image"), size=(G * 14, G * 14), mode="bilinear", align_corners=False) - s.MEAN) / s.STD
            with torch.no_grad():
                h = ((s.d(pixel_values=x).last_hidden_state[:, 1:] - s.n2pmu) @ s.n2P.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / float(s.n2["sc"]); pr = torch.as_tensor(y[None, :3], device=DEV)
                y[:3] = (s.near2(h, torch.cat([(torch.as_tensor(st, device=DEV) - s.n2mu) / s.n2sd, pr], 1)) + pr)[0].cpu().numpy()
        return y[:3] / 10, y[3:6] / 10, float(y[6])
def feat(sc, prior, sn):
    o = sc.o; e = sc.eef(); r0, r1, lf = sn(o, prior); st = M.rawstate(o).astype(np.float32).copy(); st[:3] = 0; w = float(o["robot0_gripper_qpos"][0]); dw = 0.0 if sc.wprev is None else w - sc.wprev; dz = 0.0 if sc.zprev is None else e[2] - sc.zprev
    return np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), prior[:3] - e, prior[3:6] - e, [np.tanh(lf), dw * 100, dz * 100]]).astype(np.float32)
class Head:
    def __init__(s, p):
        H = torch.load(p, weights_only=False, map_location="cpu"); s.net = M.make_head(H["d_in"], H["hidden"]).to(DEV).eval(); s.net.load_state_dict(H["net"]); s.mu = torch.as_tensor(H["mu"], device=DEV); s.sd = torch.as_tensor(H["sd"], device=DEV)
    def __call__(s, x):
        if len(x) < len(s.mu): x = np.r_[x, np.zeros(len(s.mu) - len(x), np.float32)].astype(np.float32)   # ★ 11/14 什器の型を足した頭(44 次元): 掴んで置く型は末尾を 0 詰め
        with torch.no_grad(): y = s.net((torch.as_tensor(x, device=DEV) - s.mu) / s.sd).cpu().numpy()
        y[6] = 1.0 if y[6] > 0 else -1.0; return np.clip(y, -1, 1)
def noisy_prior(sc, rng):
    sig = rng.choice([.02, .04, .08]); ps = float(os.environ.get("PRIOR_PLACE_SIG", 0)) or 1.5 * sig   # ★ 11/10 夜 PRIOR_PLACE_SIG: 置き場所の見当の誤差を ft11 の実力(0.2〜0.4cm)に寄せる(±5mm 留めと組)
    return np.r_[sc.o0 + rng.normal(0, sig, 3) * [1, 1, .5], (sc.tgt if sc.tgt is not None else sc.o0) + rng.normal(0, ps, 3) * [1, 1, .5]]
def teach(a):
    guard(); sn = Sense(a.ref); hd = Head(a.head) if a.head else None; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); i = int(a.shard.split("/")[0]); rng = np.random.default_rng(a.seed * 37 + i); pr = random.Random(a.seed * 11 + i); nok = nall = nfr = 0
    solved = {re.sub(r"_\d+$", "", p.stem) for p in Path(a.solved).glob("*.npz")} if a.solved else None
    for bp in M.shard_of(sorted(Path(a.tasks).glob("*.bddl")), a.shard):
        if solved is not None and bp.stem[:120] not in solved: continue
        try: sc = M.Scene(bp)
        except BaseException as e: print("環境失敗", bp.stem[:60], type(e).__name__, flush=True); continue
        for ep in range(a.eps):
            eid = a.seed * 1000 + ep; fp = out / f"{bp.stem[:120]}_{eid}.npz"
            if fp.exists(): continue
            try: sc.reset(eid)
            except BaseException as e: print("リセット失敗", bp.stem[:50], type(e).__name__, flush=True); continue
            if not sc.obj or sc.tgt is None: break
            prior = noisy_prior(sc, rng); T = M.Teacher(); X, Y = [], []; drv = "teacher"; left = 10 ** 9
            if hd: drv = "student" if pr.random() > a.beta else "teacher"; left = pr.randint(8, 40)
            nall += 1
            while sc.t < M.MAXS and not sc.done:
                x = feat(sc, prior, sn); ta = T.act(sc.eef(), sc.op(), sc.tgt, float(sc.o["robot0_gripper_qpos"][0]), sc.o0); X.append(x); Y.append(ta)
                sc.step(ta if drv == "teacher" else hd(x)); left -= 1
                if left <= 0 and hd: drv = "student" if pr.random() > a.beta else "teacher"; left = pr.randint(8, 40)
            nok += sc.ok()
            if hd or sc.ok(): np.savez_compressed(fp, x=np.stack(X), y=np.stack(Y)); nfr += len(X)
            print(f"{bp.stem[:55]} ep{eid} 成功 {sc.ok()} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} | 累計 {nok}/{nall} コマ {nfr}", flush=True)
        sc.env.close()
    print("TEACH_DONE", a.shard, nok, nall, nfr, flush=True)
def bowz(X):   # ★ 11/09 BOW_ZERO=1: 指示文の箱(末尾 BOW 次元)を 0 にして学ぶ。学習外の課題で頭が寄らない(Qwen 5cm 内 53 のうち 10)のは課題の覚え込みかを確かめる
    nb = int(os.environ.get("BOW", 0))
    if os.environ.get("BOW_ZERO") and nb: X = X.copy(); X[:, -nb:] = 0
    return X
def train(a):
    fs = [p for d in a.data.split(",") for p in sorted(Path(d).glob("*.npz"))]; names = {}; X, Y, ti, TM = [], [], [], []
    for p in fs:
        z = np.load(p); X.append(z["x"]); Y.append(z["y"]); ti += [names.setdefault(re.sub(r"_\d+$", "", p.stem), len(names))] * len(z["y"])
        g = z["y"][:, 6] > 0; ch = np.where(g[1:] != g[:-1])[0]; m = np.zeros(len(g), bool)   # ★ 11/08 先生の指が切り替わる前後 5 コマ
        for c in ch: m[max(0, c - 4):c + 6] = True
        TM.append(m)
    X = np.concatenate(X); X = bowz(X); Y = np.concatenate(Y); ti = np.array(ti); TM = np.concatenate(TM); GW = float(os.environ.get("GW", 1)); print(f"切り替え前後 {TM.mean():.3f} GW {GW}", flush=True); print(f"試行 {len(fs)} 課題 {len(names)} コマ {len(X)} 次元 {X.shape[1]}", flush=True); va = ti % 8 == 0; mu = X[~va].mean(0); sd = X[~va].std(0); sd = np.where(sd < 1e-6, 1.0, sd); sd = np.where(sd < 1e-3, 1.0, sd)   # ★ 11/07 学習で一定の列(出ない単語など)を 1e-6 で割ると本番で爆発する
    Xt = torch.as_tensor((X - mu) / sd, device=DEV, dtype=torch.float32); Yt = torch.as_tensor(Y, device=DEV); Wt = torch.as_tensor(TM, device=DEV, dtype=torch.float32); DW = torch.ones(Y.shape[1], device=DEV); DW[6] = GW; it = np.where(~va)[0]; iv = torch.as_tensor(np.where(va)[0], device=DEV); net = M.make_head(X.shape[1], a.hidden).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * max(1, len(it) // 512))
    for ep in range(a.epochs):
        np.random.shuffle(it); net.train(); run = n = 0
        for j in range(0, len(it) - 511, 512):
            b = torch.as_tensor(it[j:j + 512], device=DEV); l = ((net(Xt[b] + .02 * torch.randn_like(Xt[b])) - Yt[b]).abs() * DW).mean(1); l = (l * (1 + (GW - 1) * Wt[b])).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step(); run += l.item(); n += 1
        if ep + 1 == a.epochs:
            net.eval()
            with torch.no_grad(): print(f"  周 {ep+1} 学習 {run/max(n,1):.4f} 課題外 {(net(Xt[iv]) - Yt[iv]).abs().mean().item():.4f}", flush=True)
    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, mu=mu.astype(np.float32), sd=sd.astype(np.float32), d_in=X.shape[1], hidden=a.hidden), a.head); print("TRAIN_DONE", flush=True)
def evaluate(a):
    guard(); sn = Sense(a.ref); hd = None if a.sense_teacher else Head(a.head); QA = {}; rng = np.random.default_rng(0); rows = []
    if a.qwen_json:
        for r in json.load(open(a.qwen_json)):
            v = lambda k: (lambda m: [float(m.group(i)) / 1000 for i in (1, 2, 3)] if m else None)(re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', r["ans"]))
            if v("pick"): QA[(r["task"], r["ep"])] = (v("pick"), v("place"))
    names = M.shard_of([l.strip() for l in open(a.list) if l.strip() and not l.startswith("#")], a.shard)
    for n in names:
        bp = Path(a.bddl) / f"{n}.bddl"; ip = Path(a.init_dir) / f"{n}.pruned_init"
        try: sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None)
        except BaseException as e_: print("環境失敗", n[:60], type(e_).__name__, flush=True); continue   # ★ 11/10 u55 には場面を作れない課題がある(skip_no_init)
        for ep in range(int(os.environ.get("EP0", 0)), int(os.environ.get("EP0", 0)) + int(os.environ.get("EPS", 2))):   # ★ 11/10 EP0/EPS: 評価 init 以外の初期状態で数を増やす(ENDS_ALL と init 無し)
            sc.reset(ep); t = sc.tgt if sc.tgt is not None else sc.o0
            if a.qwen_json:
                q = QA.get((n, ep)); e = sc.eef(); prior = np.r_[q[0], q[1] if q[1] is not None else q[0]] if q else np.r_[e, e]
            else: prior = np.r_[sc.o0 + rng.normal(0, a.goal_noise, 3) * [1, 1, .5], t + rng.normal(0, 1.5 * a.goal_noise, 3) * [1, 1, .5]]
            T = M.Teacher(); T.gate = float(os.environ.get("SENSE_GATE", T.gate)); ER = []; ERP = []; JP = []; EZ = []; OPN = False; WP_ = None; OFF = None; OH0 = None; ZL = None; OS = None; PS = None
            if os.environ.get("RIM") and any(k in sc.obj for k in os.environ.get("RIM_KEYS", "bowl,plate").split(",")): T.rim = M.rim_of(sc)   # ★ 11/08 縁つまみの規則の上限(縁の位置は本当の形 = 測定専用)
            TS = M.Teacher(); TS.rim = T.rim; SH = []   # ★ 11/10 影: 同じ手先の位置で本当の位置を渡した先生の答えと毎 step 比べる(どの量のずれで答えが分かれたか。測定専用、動かすのは推定の側)
            while sc.t < M.MAXS and not sc.done:
                if a.sense_teacher:   # ★ 11/07 測定専用(規則なので提出不可): 先生に補正器の出力だけを渡す = 見る力の上限
                    e = sc.eef(); r0, r1, lf = sn(sc.o, prior); oh = e + r0; CL = float(os.environ.get("SENSE_CLIP", 0)); w = float(sc.o["robot0_gripper_qpos"][0]); OPN = OPN or w > .036; WST = WP_ is not None and abs(w - WP_) < 2e-4; WP0_ = WP_; WP_ = w; lifted = (lf > 0 or (os.environ.get("HELD_W") and M.held_by_fingers(w, None if WP0_ is None else w - WP0_, OPN))) and w > M.HW_LO;  tp = sc.op(); oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -CL, CL) if CL and not lifted else oh[:2]   # ★ 11/07 指が閉じ切りなら持っていない。★ 11/10 HELD_W: 指が途中(0.4〜3cm)で止まっていれば挟んでいる = 持っている(補正器の持ち上げ判定が外れて持ち上げ中に開いた)
                    if not lifted and np.linalg.norm(tp - e) < .12: JP.append(float(np.linalg.norm((oh - OH0)[:2])) if OH0 is not None else 0.0)
                    OH0 = oh.copy() if not lifted else None   # ★ 11/09 掴む推定の step 間の揺れ(ならす前)
                    ZC = float(os.environ.get("SENSE_ZCLIP", 0))   # ★ 11/09 補正器が高さを Qwen の答えから動かせる幅(棚の上の椀で 1.129→0.94 に引き下げ、手が棚の横で空を掴んだ)
                    if ZC and not lifted: oh[2] = prior[2] + np.clip(oh[2] - prior[2], -ZC, ZC)
                    EMA = float(os.environ.get("SENSE_EMA", 0))   # ★ 11/09 掴む位置の推定を毎 step の指数平均でならす(本当の位置 + 毎 step 2cm の揺れで 12→3/80、固定 2cm なら 15)。見る側の処理で段取りは切り替えない
                    if EMA and not lifted: OS = oh.copy() if OS is None else EMA * oh + (1 - EMA) * OS; oh = OS.copy()
                    if ZL is None or (not lifted and w > .03): ZL = float(oh[2])   # ★ 11/07 物の元の高さは持つ前の推定で固定。毎 step 推定から作ると持ち上げた分だけ目標が上がり続けた
                    if os.environ.get("HELD_W"):   # ★ 11/10 指で持ち判定のときは物が手と一緒に動く: 掴む直前の手先からの差を保つ(補正器の位置が元の場所に残ると置き場の上へ運べない)
                        if not lifted: OFF = oh - e
                        elif lf <= 0 and OFF is not None: oh = e + OFF
                    oh[2] = max(oh[2], ZL + .03) if lifted else min(oh[2], ZL + .01); o0h = np.r_[prior[:2], ZL]
                    if not lifted and np.linalg.norm(tp - e) < .12: ER.append(float(np.linalg.norm((oh - tp)[:2]))); EZ.append(float(oh[2] - tp[2])) if not lifted and np.linalg.norm(tp - e) < .12 else None
                    if os.environ.get("TRUE_PICK_Z") and not lifted: oh[2] = tp[2]; ZL = float(sc.o0[2]); o0h = np.r_[o0h[:2], ZL]   # ★ 11/09 分解: 掴む高さだけ本当(水平は推定のまま)
                    if os.environ.get("TRUE_PICK"): oh = tp.copy(); o0h = sc.o0.copy()   # ★ 11/08 分解: 掴む側だけ本当の位置
                    if os.environ.get("TRUE_NOISE"):   # ★ 11/08 本当の位置 + 試行ごとに固定の水平ずれ σ[m](見る精度がいくつあれば足りるかの曲線)
                        if sc.t == 0 or not hasattr(sc, "tn") or os.environ.get("TN_JIT"):   # ★ TN_JIT=1: 毎 step 引き直す(推定の揺れ) / TN_Z: 高さのずれ σ[m]
                            g = np.random.default_rng((hash((n, ep)) + (sc.t if os.environ.get("TN_JIT") else 0)) % 2**32); sg_, zs_ = float(os.environ["TRUE_NOISE"]), float(os.environ.get("TN_Z", 0)); sc.tn = (np.r_[g.normal(0, sg_, 2), g.normal(0, zs_)], np.r_[g.normal(0, sg_, 2), g.normal(0, zs_)])
                        if not lifted: oh = oh + sc.tn[0] * float(os.environ.get("TN_PICK", 1))
                    pl = prior[3:6] if a.prior_place else e + r1
                    PC = float(os.environ.get("PLACE_CLIP", 0))   # ★ 11/09 置く側も補正の幅を Qwen の答えから絞る(水平 PC・高さ PC)
                    if PC and not a.prior_place: pl = prior[3:6] + np.clip(pl - prior[3:6], -PC, PC)
                    if EMA: PS = pl.copy() if PS is None else EMA * pl + (1 - EMA) * PS; pl = PS.copy()
                    if os.environ.get("TRUE_PLACE") and sc.tgt is not None: pl = sc.tgt.copy()   # ★ 11/08 分解: 置く側だけ本当の位置
                    if os.environ.get("TRUE_NOISE"): pl = pl + sc.tn[1] * float(os.environ.get("TN_PLACE", 1))   # ★ TN_PICK/TN_PLACE=0 で片側だけずらす
                    if lifted and sc.tgt is not None and np.linalg.norm((e - sc.tgt)[:2]) < .30: ERP.append(float(np.linalg.norm((pl - sc.tgt)[:2])))   # ★ 11/08 動かしている最中の置く側の誤差(手元の 1.87cm と比べる)
                    act = T.act(e, oh, pl, w, o0h)
                    if sc.tgt is not None:
                        as_ = TS.act(e, tp, sc.tgt, w, sc.o0); lt_ = bool(tp[2] - sc.o0[2] > .02)
                        SH.append((sc.t, int((act[6] > 0) != (as_[6] > 0)), float(np.linalg.norm(act[:3] - as_[:3])), float(np.linalg.norm((oh - tp)[:2])), float(oh[2] - tp[2]), float(np.linalg.norm((pl - sc.tgt)[:2])), float(pl[2] - sc.tgt[2]), int(bool(lifted)), int(lt_), float(o0h[2] - sc.o0[2]), float(w), float(np.linalg.norm((e - tp)[:2])), float(e[2] - tp[2]), float(np.linalg.norm((tp - sc.tgt)[:2])), float(tp[2] - sc.o0[2])))
                    if os.environ.get("TRACE") and (sc.t % 5 == 0 or (w < .036 and not lifted)): print(f"  t{sc.t} e {np.round(e,3)} oh {np.round(oh,3)} 本当 {np.round(tp,3)} 差xy {np.linalg.norm((oh-e)[:2]):.3f} 指 {w:.3f} a {np.round(act[[0,1,2,6]],2)} lifted {lifted}", flush=True)   # ★ 11/09 真上で止まる 6 試行の追跡
                    sc.step(act)
                else: sc.step(hd(feat(sc, prior, sn)))
            rows.append(sc.row(ep))
            if SH:
                A_ = np.array(SH); dv = (A_[:, 1] > 0) | (A_[:, 2] > .5); k_ = next((i for i in range(len(A_) - 3) if dv[i:i + 4].all()), None)   # 4 step 続けて答えが分かれた最初の時刻
                rows[-1]["sh"] = dict(n=len(A_), div=int(dv.sum()), grip=int(A_[:, 1].sum()), l10=int(((A_[:, 7] == 1) & (A_[:, 8] == 0)).sum()), l01=int(((A_[:, 7] == 0) & (A_[:, 8] == 1)).sum()), first=None if k_ is None else dict(zip("t grip mv exy ez pxy pz ls lt z0 w hxy hz".split(), [round(float(v), 4) for v in A_[k_]])))
                li_ = np.where(A_[:, 14] > .02)[0]; re_ = [i for i in li_ if i + 1 < len(A_) and A_[i + 1, 14] <= .02 or A_[i, 10] > .036] if len(li_) else []   # ★ 11/10 段: 持ち上げ → 運ぶ → 離す(本当の位置で数える)
                rows[-1]["fun"] = dict(tl=int(li_[0]) if len(li_) else -1, dmin=round(float(A_[:, 13].min()), 3), dfin=round(float(A_[-1, 13]), 3), lfin=round(float(A_[-1, 14]), 3), tre=int(re_[0]) if re_ else -1, dre=round(float(A_[re_[0], 13]), 3) if re_ else -1, pre=round(float(A_[re_[0], 5]), 3) if re_ else -1, pzre=round(float(A_[re_[0], 6]), 3) if re_ else -1, hzre=round(float(A_[re_[0], 12]), 3) if re_ else -1)
                print(f"  段 {rows[-1]['fun']}", flush=True)
                print(f"  影 分かれ {int(dv.sum())}/{len(A_)} 指 {int(A_[:, 1].sum())} 持ち判定 推定だけ {rows[-1]['sh']['l10']} 本当だけ {rows[-1]['sh']['l01']} 最初 {rows[-1]['sh']['first']}", flush=True)
            print(f"{n[:60]} ep{ep} 成功 {sc.ok()} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} 最接近 {sc.eemin:.3f} 近の誤差 {np.median(ER) if ER else -1:.3f} 揺れ {np.median(JP) if JP else -1:.4f} 高さ誤差 {np.median(EZ) if EZ else -9:.3f} 置く誤差 {np.median(ERP) if ERP else -1:.3f} 遠 {ERP[0] if ERP else -1:.3f} | 累計 {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
        sc.env.close()
    json.dump(rows, open(a.out, "w"), ensure_ascii=False); print(f"EVAL_DONE 成功 {sum(r['success'] for r in rows)}/{len(rows)} 持ち上げ3cm {sum(r['lift'] > .03 for r in rows)} 5cm以内 {sum(r['ee_min'] < .05 for r in rows)} 衝突 {sum(r['collided'] for r in rows)}", flush=True)
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["teach", "train", "eval"]); ap.add_argument("--ref"); ap.add_argument("--sense-teacher", action="store_true"); ap.add_argument("--prior-place", action="store_true"); ap.add_argument("--solved", default=""); ap.add_argument("--head"); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--tasks", default="work/t3lite/gtr_bddl"); ap.add_argument("--eps", type=int, default=6); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--shard", default="0/1"); ap.add_argument("--beta", type=float, default=.3); ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--qwen-json", default=""); ap.add_argument("--goal-noise", type=float, default=0.0); ap.add_argument("--list", default="work/evalcfg/t3_u40.txt"); ap.add_argument("--bddl", default="work/t3_u55"); ap.add_argument("--init-dir", default="work/t3_u55_init")
if __name__ == "__main__":
    a = ap.parse_args(); {"teach": teach, "train": train, "eval": evaluate}[a.cmd](a)
