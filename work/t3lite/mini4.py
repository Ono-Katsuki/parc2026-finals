#!/usr/bin/env python3
"""★ 11/07 超ミニの頭 v4: 先生の答えを本当の位置でなく補正器の出力から作る(データ生成専用)。答えが頭の入力だけで決まるので、見えないものを真似させない。
   v3 は本当の位置の先生を写して 0/80。同じ規則に補正器の出力を渡すと 1/80(提出不可の測定)→ それを頭に覚えさせる。
   usage: mini4.py teach --ref R --out D --eps 8 --seed S --shard k/n [--head H --beta .3]
          mini4.py eval --ref R --head H --qwen-json J --shard k/3 --out O   (学習は mini3.py train)"""
import argparse, json, math, os, random, re, sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini3 as X; M = X.M; sys.argv = _av
import numpy as np, torch
GATE = float(os.environ.get("SENSE_GATE", .012)); CLIP = float(os.environ.get("SENSE_CLIP", 0))
NB = int(os.environ.get("BOW", 0))   # ★ 11/07 指示文の単語を crc32 で NB 個の箱へ(0 なら入れない)。椀は縁、他は中心を掴む → 頭が物の種類を知る手段
TYPEF = int(os.environ.get("BOW_TYPE", 0)); HFEAT = int(os.environ.get("HFEAT", 0))   # ★ 11/09 指示文の箱の代わりに物の種類 2 ビット(椀・皿か / 白い椀か)。手本は本当の物の名前、評価・提出は Qwen の答えの "object" から
def otype(name):
    n = (name or "").lower().replace("_", " "); return np.array(["bowl" in n or "plate" in n, "white" in n and "bowl" in n], np.float32)
RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}   # 縁の半径・上端の高さ(黒い椀 / 白い椀、rim_geometry の実測)
YHOLD = int(os.environ.get("YHOLD", 0))   # ★ 11/11 昼 手先の yaw を開始時の向きへ戻す回転の指令(全課題共通・決定論的な後処理。頭の出力は並進と指だけ)。回転の指令が厳密に 0 だと制御器は向きの目標を開始時のまま持ち続け、縁つまみの手前で並進と釣り合って止まる(本当の位置 82 本で 62 → 69)
CARRYG = float(os.environ.get("CARRYG", 0))
FXDEB = int(os.environ.get("FXDEB", 999)); HLAT = float(os.environ.get("HLAT", 0)); HLATN = int(os.environ.get("HLATN", 5)); TRUE4 = os.environ.get("TRUE4", "")   # ★ 11/13 分解用(測定専用・既定オフ): "k" = 掴む側を本当の位置に・"l" = 置く側を本当の位置に・"q" = 掴む側を t=0 の見当(Qwen の答え)のまま固定(補正器なし)
YTH = [0.0]   # ★ 11/12 手先の目標 yaw[度、開始時の向きから]。既定 0 = 開始時の向きへ戻す(従来どおり)。YAWT=true(測定専用)= 本当の物の yaw から回して掴む型の目標(本: 物の yaw + 110 を ±90 に畳む)
YNET = []; YNETM = []
FPN = []; FPY = [None]   # FPY: 中心の網が同じ 1 回で読んだ柄の向き(FPNET_YAW=1 のとき fry_yaw がこれを返す)
def fry_ctr(sc, prior, name):   # ★ 11/13 フライパンの中心の直し: t=0 の正面の絵と位置の見当から、見当 → 鍋の中心 の水平のずれを読む(fp_net.py の網 FPNET)。対象外は None。返り値は直した見当(3)
    if not (os.environ.get("FRYH") and os.environ.get("FPNET") and "fry" in (name or "").lower()): return None
    import yaw_net as YN, fp_net as FN
    if not FPN:
        H = torch.load(os.environ["FPNET"], weights_only=False, map_location="cpu"); m = FN.FPNet(int(H["d"]), no=int(H.get("no", 4))).to("mps").eval(); m.load_state_dict(H["net"]); FPN.extend([m, YN.Enc((H["ref"] if "ref" in H else os.environ["YAWNET"]), "mps")])
    with torch.no_grad(): y = FPN[0](FPN[1](np.asarray(sc.o["agentview_image"])[None]), torch.as_tensor(((np.asarray(prior[:3], np.float32) - YN.GMU) / YN.GSD)[None], device="mps"))[0].cpu().numpy()
    FPY[0] = FN.read(y)[0]; return np.r_[np.asarray(prior[:2]) + FN.read(y)[1], prior[2]]
YNETF = []
def fry_yaw(sc, prior, name):   # ★ 11/13 フライパンの柄の向き(全周、度)を t=0 の正面の絵と位置の見当から読む(yaw_net.py --full の網 YAWNET_FP)。型は name(評価・提出は Qwen の答えの物の名前)で決める。対象外は None
    if not (os.environ.get("FRYH") and os.environ.get("YAWT") == "model" and (os.environ.get("YAWNET_FP") or os.environ.get("FPNET_YAW")) and "fry" in (name or "").lower()): return None
    if os.environ.get("FPNET_YAW") and os.environ.get("FPNET") and FPY[0] is not None: return FPY[0]
    import yaw_net as YN
    if not YNETF:
        H = torch.load(os.environ["YAWNET_FP"], weights_only=False, map_location="cpu"); m = YN.YawNet(int(H["d"])).to("mps").eval(); m.load_state_dict(H["net"]); YNETF.extend([m, YNET[1] if YNET else YNETM[1] if YNETM else YN.Enc((H["ref"] if "ref" in H else os.environ["YAWNET"]), "mps")])
    with torch.no_grad(): y = YNETF[0](YNETF[1](np.asarray(sc.o["agentview_image"])[None]), torch.as_tensor(((np.asarray(prior[:3], np.float32) - YN.GMU) / YN.GSD)[None], device="mps"))[0].cpu().numpy()
    return math.degrees(math.atan2(float(y[1]), float(y[0])))
def yth_set(sc, prior=None):
    YTH[0] = 0.0
    if os.environ.get("YAWT") == "true":
        q = sc.o.get(f"{sc.obj}_quat"); pl = M.yaw_plan(sc.obj, M.yaw_of(q)) if q is not None else None; YTH[0] = pl[1] if pl else 0.0
    elif os.environ.get("YAWT") == "model" and prior is not None and os.environ.get("YAWNET_MK") and "moka" in (sc.obj or "").lower():   # ★ 11/13 モカ: 物の yaw が 0/180 付近だと指が取っ手に載る → モカだけの向きの網(yawmk*.pt)で 物の yaw + 90 へ。既定オフ
        import yaw_net as YN
        if not YNETM:
            H = torch.load(os.environ["YAWNET_MK"], weights_only=False, map_location="cpu"); m = YN.YawNet(int(H["d"])).to("mps").eval(); m.load_state_dict(H["net"]); YNETM.extend([m, YNET[1] if YNET else YN.Enc((H["ref"] if "ref" in H else os.environ["YAWNET"]), "mps")])
        with torch.no_grad(): y = YNETM[0](YNETM[1](np.asarray(sc.o["agentview_image"])[None]), torch.as_tensor(((np.asarray(prior[:3], np.float32) - YN.GMU) / YN.GSD)[None], device="mps"))[0].cpu().numpy()
        YTH[0] = float(np.clip(YN.theta_of(y), -M.YMAX, M.YMAX))
    elif os.environ.get("YAWT") == "model" and prior is not None and "book" in (sc.obj or "").lower():   # ★ 11/12 夜 t=0 の正面の絵と物の位置の見当から向きを読む(yaw_net.py)。いまは本の型だけ
        import yaw_net as YN
        if not YNET:
            H = torch.load(os.environ["YAWNET"], weights_only=False, map_location="cpu"); m = YN.YawNet(int(H["d"])).to("mps").eval(); m.load_state_dict(H["net"]); YNET.extend([m, YN.Enc((H["ref"] if "ref" in H else os.environ["YAWNET"]), "mps")])
        with torch.no_grad(): y = YNET[0](YNET[1](np.asarray(sc.o["agentview_image"])[None]), torch.as_tensor(((np.asarray(prior[:3], np.float32) - YN.GMU) / YN.GSD)[None], device="mps"))[0].cpu().numpy()
        YTH[0] = float(np.clip(YN.theta_of(y), -M.YMAX, M.YMAX))
def yhold(sc, q0, u):
    if YHOLD: u[3] = u[4] = 0.0; u[5] = float(np.clip((M.wr(YTH[0] - M.hand_yaw(sc.o["robot0_eef_quat"], q0)) if YTH[0] else -M.hand_yaw(sc.o["robot0_eef_quat"], q0)) / M.YKR, -0.3, 0.3))   # 目標 0 のときは従来の式そのまま(ビット一致を保つ)
    return u
HOLDC = float(os.environ["HOLDC"]) if os.environ.get("HOLDC") else None; HDEB = int(os.environ.get("HDEB", 0)); GOFS = int(os.environ.get("GOFS", 0))   # ★ 11/11 昼 物の種類で決まる掴む点のずれ(本 = 中心の 10cm 上の縁。公式の配布課題は本当の位置で 0 → 20/20、手先は回さなくてよい)。見えた物の位置と見当をずらすだけで、頭の入力の形は変えない
GOFSZ = float(os.environ.get("GOFSZ", 0.10))   # ★ 11/12 本の掴む点の高さ(底から)。既定 0.10 = 上端の 2.4cm 下
GOFSB = float(os.environ.get("GOFSB", .02))   # ★ 11/12 平たい小箱(プリン)の掴む点を下げる量[m]。既定の掴む点は中心の 2cm 上で閉じる(許容 1.2cm)ので、厚み 3cm の箱は指が上面の上で空を切る(トレイのプリン 先生 0/4 → 2cm 下げで 2/4+done 2)
GOFST = float(os.environ.get("GOFST", 0))
def gofs_of(name):
    n = (name or "").lower()
    for kv in filter(None, os.environ.get("TGOFS", "").split(",")):   # ★ 11/13 測定用: 型(名前の部分文字列):掴む点の上下[m] を並べる(例 butter:-.02)。既定は空 = 従来どおり
        if kv.split(":")[0] in n: return np.array([0.0, 0.0, float(kv.split(":")[1])])
    if GOFS and "book" in n: return np.array([0.0, 0.0, GOFSZ])
    if GOFSB and "pudding" in n: return np.array([0.0, 0.0, -GOFSB])
    if GOFST and "salad" in n: return np.array([0.0, 0.0, GOFST])   # ★ 11/13 背の高い瓶: 手のひらが瓶の頭に載り、物の原点の 9.0cm 上までしか下がれない(既定の掴む点 = 中心 + 2cm に届かず、寄り直しを繰り返す)。既定 0 = 従来どおり
    return np.zeros(3)
AEMA = float(os.environ.get("AEMA", 0)); RV2 = int(os.environ.get("RVIS2", 0))   # ★ 11/10 夜 RVIS2: 種類 2 ビットの代わりに縁の半径・高さ(物の名前から決まる定数、rimgeo_u40 の実測)を 2 つの数で渡す。マグも縁つまみ
rvis_of = M.rvis_of
def set_rim(T, flags):   # 縁つまみを見える情報(種類 2 ビット / RVIS2 は半径・高さ)だけで決める
    if RV2:
        if flags[0] > 0: T.rim = ((0.0, 0.0), 0.0); T.rimvis = (float(flags[0]) * 0.05, float(flags[1]) * 0.1)
        return
    if flags[0]: T.rim = ((0.0, 0.0), 0.0); T.rimvis = RVIS[int(flags[1])]
def bow(text):
    import zlib; v = np.zeros(NB, np.float32)
    for w_ in re.findall(r"[a-z]+", text.lower()): v[zlib.crc32(w_.encode()) % NB] = 1.0
    return v
class Ctx:   # 物の元の高さ(持つ前の推定で固定)と 1 step 前の値だけを覚える
    def __init__(s, sc=None, oname=None, fyaw=None):
        s.ZL = None; s.wp = None; s.zp = None; s.T = M.Teacher(); s.T.gate = GATE; s.opn = False; s.wst = False; s.wmp = None; s.f2p = None; s.f2m = 0.0; s.off = None; s.hb = 99; s.hn = 0; s.hl = False
        s.gofs = gofs_of(oname if oname is not None else (sc.obj if sc is not None else ""))
        s.pofs = np.zeros(3); s.fixp = False; s.grab = False   # fixp: 掴む点を t=0 の見当のまま固定する型(補正器を使わない)
        if os.environ.get("FRYH") and sc is not None and (fyaw is not None or (os.environ.get("YAWT") != "model" and "fry" in (sc.obj or "").lower())):   # ★ 11/13 測定用: フライパンは柄を掴む(物の座標の x に 15cm、M.gyaw_of)。向きは本当の yaw に FRYH_ERR 度の誤差を足せる(YAWT=true と対で使う)。既定オフ
            q = sc.o.get(f"{sc.obj}_quat"); s.gofs = M.yaw_plan("frypan", fyaw)[0] if fyaw is not None else M.yaw_plan(sc.obj, M.yaw_of(q) + float(os.environ.get("FRYH_ERR", 0)))[0] if q is not None else s.gofs   # fyaw: 柄の向きの網の答え(fry_yaw、YAWT=model)
            u_ = s.gofs[:2] / (np.linalg.norm(s.gofs[:2]) + 1e-9); s.gofs = np.r_[u_ * float(os.environ.get("FRYO", .15)), s.gofs[2]]; s.pofs = np.r_[u_ * float(os.environ.get("FRYP", .20)), 0.0]   # FRYO: 見た中心から柄の向きへ手をずらす量(既定 .15)・FRYP: 置くとき手を置き場からずらす量(既定 .20)   # 実測: 見た中心は柄の側へ寄り、手は中心から 16〜26cm(中央 20)の所を掴む → 置くときは手を 置き場 + 20cm(柄の向き)へ
        s.T.cadd = CARRYG * max(0.0, float(s.gofs[2])) + (float(os.environ.get("FRYC", 0)) if np.any(s.pofs) else 0.0)   # ★ 11/12 夜 CARRYG: 掴む点が物の中心より上にある型(本 +8.5cm)は、その分だけ下に長い → 運ぶ高さに足す(仕切り箱の壁を越える。既定 0 = 従来どおり)
        if TYPEF and RV2: rv = rvis_of(oname if oname is not None else (sc.obj if sc is not None else "")); s.bow = np.array([rv[0] / 0.05, rv[1] / 0.1] if rv else [0.0, 0.0], np.float32); return
        if TYPEF: s.bow = otype(oname if oname is not None else (sc.obj if sc is not None else "")); return
        s.bow = bow(" ".join(re.search(r"\(:language\s+(.*?)\)\s*\n", sc.text, re.S).group(1).split())) if NB and sc is not None else np.zeros(0, np.float32)
        if NB and os.environ.get("BOW_ZERO"): s.bow = np.zeros(NB, np.float32)   # ★ 11/09 学習と同じく 0
def _con(sc):   # ★ 11/12 測定専用(TRACE_CON): 運ぶ物に触れている geom の名前(成功条件 = 領域の中 + 動かない場面との接触。何に載って止まったかを見る)
    env = getattr(sc.env, "env", sc.env); sim = env.sim; og = set()
    for g in getattr(env.get_object(sc.obj), "contact_geoms", []):
        try: og.add(sim.model.geom_name2id(g))
        except Exception: pass
    out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if (c.geom1 in og) != (c.geom2 in og): out.add(sim.model.geom_id2name(c.geom2 if c.geom1 in og else c.geom1) or "?")
    return ",".join(sorted(out))[:160]
def _fcon(sc):   # ★ 11/13 測定専用(TRACE_FCON): 指・手に触れている geom の名前(降下が止まる相手を見る)
    env = getattr(sc.env, "env", sc.env); sim = env.sim; out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]; n1 = sim.model.geom_id2name(c.geom1) or "?"; n2 = sim.model.geom_id2name(c.geom2) or "?"
        g1 = n1.startswith(("gripper0_", "robot0_")); g2 = n2.startswith(("gripper0_", "robot0_"))   # 11/13 腕の胴(robot0_*)も拾う
        if g1 != g2: out.add((n1 if g1 else n2).replace("gripper0_", "") + ">" + (n2 if g1 else n1))
    q = sim.data.qpos[env.robots[0]._ref_joint_pos_indexes]; r = sim.model.jnt_range[env.robots[0]._ref_joint_indexes]; m = np.minimum(q - r[:, 0], r[:, 1] - q)   # 11/13 関節の限界までの余裕(rad)
    return ",".join(sorted(out))[:220] + " 関節余裕 " + " ".join("%.2f" % v for v in m)
MIDGT = os.environ.get("MIDGT"); MIDK = int(os.environ.get("MIDK", 25))
def midgt(sc, eid):   # ★ 11/12 MIDGT: Qwen を一定間隔で聞き直す形(全課題共通の固定の間隔)の学習例。収集の途中の正面画像に「運ぶ物の今の位置・置き場」を付ける(形式は gt_off.py と同じ + grasped・t)。
    # 指 2 本が物に触れている間は grasped = True(学習では pick を null にする = 聞き直しても掴む点の見当を変えない、と学習済みモデルが答える)
    from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
    o = sc.o; im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]; Mx = get_camera_transform_matrix(sc.env.sim, "agentview", h, w); cn = _con(sc)
    pts = {"obj": np.asarray(sc.op(), np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64), "tgt": np.asarray(sc.tgt, np.float64)}
    pix = {k: project_points_from_world_to_camera(v[None], Mx, h, w)[0].tolist() for k, v in pts.items()}
    lang = " ".join(re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).split())
    Path(MIDGT).mkdir(parents=True, exist_ok=True); np.savez_compressed(Path(MIDGT) / f"{sc.bp.stem[:110]}_{eid}_t{sc.t}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]),
        meta=json.dumps({"task": sc.bp.stem, "ep": int(eid), "t": int(sc.t), "instruction": lang, "obj_name": sc.obj, "region": sc.region, "grasped": bool("finger1_pad" in cn and "finger2_pad" in cn), "pix_rowcol": pix, "world": {k: v.tolist() for k, v in pts.items()}}))
def see(sc, prior, sn, c):
    o = sc.o; e = sc.eef(); r0, r1, lf = sn(o, prior); r0 = (sc.op() - e) if "k" in TRUE4 else (np.asarray(prior[:3]) - e) if ("q" in TRUE4 or c.fixp) else r0; r1 = (sc.tgt - e) if "l" in TRUE4 and sc.tgt is not None else r1; r1 = r1 + c.pofs; fx = c.fixp or "q" in TRUE4; lf = 0 if fx else lf; w = float(o["robot0_gripper_qpos"][0]);   # fx: 掴む点を t=0 の見当で固定する型は、補正器の「浮いた」の読みも使わない(指だけで持ちを決める)
    if os.environ.get("FXOPN") and not (c.opn or w > .036) and sc.t < int(os.environ.get("FXOPNT", 999)): lf = 0   # ★ 11/14 FXOPN: 採点は静止 10 step(行動 0)で指が半開き(w=.020)から始まる。補正器が t=0 に「浮いている」と読むと「持っている」扱い → 閉じて上がる → 2 step 開く → また閉じる、を 300 step 繰り返した(公式マグ 2 つ init 1)。指が一度開き切るまでは「浮いた」の読みを使わない
    oh = e + r0 + c.gofs; prior = np.r_[prior[:3] + c.gofs, prior[3:6] + c.pofs, prior[6:]]   # ★ 11/13 pofs: 柄を持つ型は、手を「置き場 + 柄のずれ」へ運ぶ(既定 0)
    if HFEAT:   # ★ 11/10 規則と同じ: 一度開き切ったあとに指が途中で止まれば持っている・持っている間は物が手と一緒に動く(腕の状態の履歴だけ)
        c.opn = c.opn or w > .036; c.wst = c.wp is not None and abs(w - c.wp) < 2e-4
        ww_ = M.WIDEW if c.T.rim is None else .0388; hf = M.held_by_fingers(w, None if c.wp is None else w - c.wp, c.opn, ww_)
        if os.environ.get("FXWM"):   # ★ 11/15 FXWM: 幅の広い物の持ち判定を指 2 本の平均の幅で(手が物の中心から数 mm ずれると指 1 だけ開き切り側へ押され、持っているのに「持っていない」と読んで 230 step 止まった: 公式スープ缶 init 0・3 の通し)
            wm = (float(o["robot0_gripper_qpos"][0]) - float(o["robot0_gripper_qpos"][1])) / 2; wmp = getattr(c, "wmp", None); c.wmp = wm
            f2 = -float(o["robot0_gripper_qpos"][1]); f2p = getattr(c, "f2p", None); c.f2p = f2; c.f2m = max(getattr(c, "f2m", 0.0) or 0.0, f2)
            if os.environ["FXWM"] == "2":   # ★ 11/15 昼 FXWM=2: 平均だと、空で開き切った手(指 2 が .0390 止まり)まで「持っている」と読んだ(通し u40 得 2 失 5)→ 指 2 にも指 1 と同じ規則を、自分の開き切りの幅(この回の最大)から 0.4mm 手前を閾値にして当てる
                if c.opn and f2 >= .03 and f2p is not None: hf = hf or (f2 < c.f2m - .0004 and -1.5e-4 < f2 - f2p <= 2e-5)
            elif c.opn and w >= .03 and wmp is not None: hf = hf or (wm < ww_ and -1.5e-4 < wm - wmp <= 2e-5)
        lo_ = M.HW_LO
        if HLAT:   # ★ 11/13 夜 HLAT: 縁をつまんで運ぶ間に椀が指の間で傾き、指幅が 3.4→1.7mm と縮んで下限(HW_LO .002)を割る → 「持っていない」と 1 step 読んで開き、椀を落とす(KS4 棚の上)。HLATN step 続けて指で持てたあとは、下限を HLAT まで下げる(空で閉じる途中は .002 付近を 1〜2 step で通り過ぎるので掛からない)
            c.hl = (c.hl or c.hn >= HLATN) and HLAT < w < .03   # 掛け金: 指が HLAT を割る(物が抜けて閉じ切る)か開くまで続く
            if c.hl and c.wp is not None: lo_ = HLAT; hf = hf or w - c.wp < 2e-4   # 滑って縮む間(1 step 0.7mm)も持っている扱い。開いている途中(幅が増える)は従来どおり
            c.hn = c.hn + 1 if (hf and w < .03) else 0
        if HDEB:   # ★ 11/12 HDEB: 幅の広い物は、降ろして卓に触れた瞬間に指が 0.1mm 揺れて「持っていない」と 1〜2 step 読み、開いて上がり直し、物の見当が元の場所へ戻って 300 step まで上げ下げした(公式スープ init 0)。指が開き切る(幅の上限を超える)までは HDEB step 未満の外れを持っている扱いにする
            c.hb = 0 if hf else c.hb + 1; hf = hf or (c.hb < HDEB and .03 <= w < ww_) or (fx and c.hb < FXDEB and M.HW_LO < w < .03 and c.off is not None and c.grab); c.grab = (c.grab or (hf and w < .03)) and lo_ < w < ww_   # ★ 11/13 fx: 細い柄は降ろして卓に触れると指が 0.8mm 滑り「持っていない」と読んで物の見当が元の場所(44cm 先)へ戻った → 一度指で持ったあとは FXDEB step まで外れを持っている扱い
        held = (lf > 0 or hf) and w > lo_
        if not held: c.off = oh - e
        elif lf <= 0 and c.off is not None: oh = e + c.off
        if HOLDC is not None and held and hf and c.off is not None: oh = e + c.off + np.clip(oh - e - c.off, -HOLDC, HOLDC)   # ★ 11/12 HOLDC: 指で持っている間は、物は手と一緒に動く(掴む直前の「物 − 手」のまま)。補正器は運搬中に物を手の 5〜17cm 下と読み(本当は 2.8cm)、規則がその分だけ高く上げて降ろし直していた(公式スープ: 持ち上げ 22〜26cm・経路 1.24m)。補正器の読みは掴む直前の値の ±HOLDC に収める
    else: held = lf > 0 and w > .004
    if CLIP and not held: oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -CLIP, CLIP)   # ★ 11/07 補正器は言葉を知らない。見当から離れたら別の物を見ている。持っている間は運ぶので制限しない(制限すると置き場所を通り越して走り続けた)
    if c.ZL is None or (not held and w > .03): c.ZL = float(oh[2])
    oh[2] = max(oh[2], c.ZL + .03) if held else min(oh[2], c.ZL + .01); r0 = oh - e
    dw = 0.0 if c.wp is None else w - c.wp; dz = 1.0 if c.zp is None else e[2] - c.zp; c.wp = w; c.zp = float(e[2])
    st = M.rawstate(o).astype(np.float32).copy(); st[:3] = 0
    x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e, [c.ZL - e[2], np.tanh(lf), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], c.bow] + ([np.array([float(c.opn), float(c.wst), float(held)], np.float32)] if HFEAT else [])).astype(np.float32)
    return x, (e, oh, e + r1, w, np.r_[prior[:2], c.ZL])
def teach(a):
    X.guard(); sn = X.Sense(a.ref); hd = X.Head(a.head) if a.head else None; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); i = int(a.shard.split("/")[0]); rng = np.random.default_rng(a.seed * 37 + i); pr = random.Random(a.seed * 41 + i); nok = nall = nfr = 0
    for bp in M.shard_of(sorted(Path(a.tasks).glob("*.bddl")), a.shard):
        ip_ = Path(os.environ["TEACH_INIT"]) / f"{bp.stem}.pruned_init" if os.environ.get("TEACH_INIT") else None   # ★ 11/12 公式の配布 init(TEACH_LO 番から)で収集: 頭が規則のスープ 9/10 を写せていない(7/10・ep0 失敗)
        try: sc = M.Scene(bp, torch.load(ip_, weights_only=False) if ip_ is not None and ip_.exists() else None)
        except BaseException as e: print("環境失敗", bp.stem[:60], type(e).__name__, flush=True); continue
        for ep in range(int(os.environ.get("TEACH_LO", 0)), int(os.environ.get("TEACH_LO", 0)) + a.eps):
            eid = a.seed * 1000 + ep; fp = out / f"{bp.stem[:120]}_{eid}.npz"
            if fp.exists(): continue
            try: sc.reset(eid)
            except BaseException as e: print("リセット失敗", bp.stem[:50], type(e).__name__, flush=True); continue
            if not sc.obj or sc.tgt is None: break
            prior = X.noisy_prior(sc, rng); c = Ctx(sc); XS, YS = [], []; drv = "teacher"; left = 10 ** 9; TT = M.Teacher(); TT.inhand = True if os.environ.get("TT_INHAND") else None   # ★ 11/11 本当の位置で動かす先生は、置き場が元より低い逆向き課題で INHAND が無いと運べない
            if TYPEF: set_rim(c.T, c.bow); set_rim(TT, c.bow)
            elif os.environ.get("RIM") and any(k in sc.obj for k in ("bowl", "plate")): c.T.rim = TT.rim = M.rim_of(sc)   # ★ 11/07 縁つまみ(本当の形はラベルを作るためだけに使う。頭の入力には入らない)
            true_drive = pr.random() < float(os.environ.get("DRIVE_TRUE", 0))   # ★ 11/07 補正器の先生は 2/600 しか解けず、運んで置く場面がデータに無い → 動かすのは本当の位置の先生、答えは補正器から
            if hd: drv = "student" if pr.random() > a.beta else "teacher"; left = pr.randint(8, 40)
            nall += 1; Q0 = np.asarray(sc.o["robot0_eef_quat"]).copy(); yth_set(sc, prior); TT.cadd = c.T.cadd   # ★ 11/12 夜 収集でも手首を回す型は回す(従来は常に 0)
            while sc.t < M.MAXS and not sc.done:
                X.ROT[:] = [M.hand_yaw(sc.o["robot0_eef_quat"], Q0), Q0]; x, ar = see(sc, prior, sn, c); ta = c.T.act(*ar); XS.append(x); YS.append(ta)
                if MIDGT and sc.t > 0 and (sc.t + eid) % MIDK == 0: midgt(sc, eid)
                ttrue = TT.act(sc.eef(), sc.op() + c.gofs, sc.tgt, float(sc.o["robot0_gripper_qpos"][0]), sc.o0 + c.gofs) if true_drive else None
                u_ = np.asarray(ttrue if true_drive else ta if drv == "teacher" else hd(x), float).copy()
                if AEMA: PA = u_[:3].copy() if sc.t == 0 else AEMA * u_[:3] + (1 - AEMA) * PA; u_[:3] = PA   # ★ 11/10 夜 収集も評価と同じ指数平均で動かす(答え y は平均前の規則のまま)
                sc.step(yhold(sc, Q0, u_)); left -= 1
                if left <= 0 and hd: drv = "student" if pr.random() > a.beta else "teacher"; left = pr.randint(8, 40)
            nok += sc.ok(); np.savez_compressed(fp, x=np.stack(XS), y=np.stack(YS)); nfr += len(XS)   # 答えは入力で決まるので失敗の試行も捨てない
            print(f"{bp.stem[:55]} ep{eid} 成功 {sc.ok()} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} | 累計 {nok}/{nall} コマ {nfr}", flush=True)
        sc.env.close()
    print("TEACH_DONE", a.shard, nok, nall, nfr, flush=True)
def evaluate(a):
    X.guard(); sn = X.Sense(a.ref); hd = X.Head(a.head); QA = {}; rows = []
    for r in json.load(open(a.qwen_json)):
        v = lambda k: (lambda m: [float(m.group(i)) / 1000 for i in (1, 2, 3)] if m else None)(re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', r["ans"]))
        if v("pick"): QA[(r["task"], r["ep"])] = (v("pick"), v("place"), (lambda m: m.group(1) if m else "")(re.search(r'"object"\s*:\s*"([^"]*)"', r.get("raw", ""))))
    for n in M.shard_of([l.strip() for l in open(a.list) if l.strip() and not l.startswith("#")], a.shard):
        bp = Path(a.bddl) / f"{n}.bddl"; ip = Path(a.init_dir) / f"{n}.pruned_init"
        try: sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None)
        except BaseException as e_:
            if not os.environ.get("DONE_EXTRA"): raise
            print("場面を作れない", n[:60], type(e_).__name__, flush=True); continue   # 収集専用(測定では従来どおり止める)
        for ep in range(int(os.environ.get("EVAL_LO", 0)), int(os.environ.get("EVAL_LO", 0)) + int(os.environ.get("EVAL_EPS", 2))):   # EVAL_LO: 11/14 試行番号の始まり(収集用)
            if os.environ.get("XDUMP") and os.environ.get("DONE_EXTRA") and (Path(os.environ["XDUMP"]) / f"{n[:120]}_{ep}.npz").exists(): continue   # ★ 11/20 収集のやり直しでは済んだ試行を飛ばす
            try: sc.reset(ep)
            except BaseException as e_:
                if not os.environ.get("DONE_EXTRA"): raise
                print("リセット失敗", n[:60], ep, type(e_).__name__, flush=True); continue   # 収集専用: 置けない配置は飛ばす(測定では従来どおり止める)
            q = QA.get((n, ep)); q = (list(sc.op()), list(sc.tgt), sc.obj) if os.environ.get("REQTRUE0") and sc.tgt is not None else q; e = sc.eef(); prior = np.r_[q[0], q[1] if q[1] is not None else q[0]] if q else np.r_[e, e]; fc = fry_ctr(sc, prior, (q[2] if q else "") if TYPEF else sc.obj); prior = prior if fc is None else np.r_[fc, prior[3:]]; fy = fry_yaw(sc, prior, (q[2] if q else "") if TYPEF else sc.obj); c = Ctx(sc, oname=(q[2] if q else "") if TYPEF else None, fyaw=fy); c.fixp = fc is not None; D = []; XD = []; YD = []
            Q0 = np.asarray(sc.o["robot0_eef_quat"]).copy(); yth_set(sc, prior)
            if fy is not None: YTH[0] = M.yaw_plan("frypan", fy)[1]
            if TYPEF: set_rim(c.T, c.bow)
            elif os.environ.get("RIM") and any(k in sc.obj for k in ("bowl", "plate")): c.T.rim = M.rim_of(sc)   # 規則との差を測るためだけ
            RQ = os.environ.get("REQ2"); ncl = 0; rel = None; nrq = 0   # ★ 11/14 測定専用 REQ2: 頭の指の出力が「閉じる → 開く」に変わってから REQD step 後に見当を差し替える(差し替え先 = まだ領域に入っていない最初の目標の本当の位置 = 学習し直した Qwen の答えの上限)。2 物体の課題で頭が 2 回目を運び切れるかを見る
            if RQ: gm_ = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", re.search(r"\(:goal(.*?)\n\s*\)\s*\n", sc.text, re.S).group(1)); ev_ = getattr(sc.env, "env", sc.env)
            DEX = int(os.environ.get("DONE_EXTRA", 0)); GDL = []   # ★ 11/19 「終わり」の手本の収集専用: 成功の後も DONE_EXTRA step 続ける + コマごとの本当の状態(物−置き場の水平・高さ、手−物、指の開き、聞き直しの回数、成功)を XDUMP の g に残す
            while sc.t < M.MAXS and (not sc.done or (DEX := DEX - 1) >= 0):
                if RQ and rel is not None and sc.t - rel == int(os.environ.get("REQD", 20)):
                    rel = None; ncl = 0; nrq += 1
                    for ob_, rg_ in gm_:
                        try: tg_ = np.asarray(sc.env.sim.data.get_site_xpos(rg_)).copy()
                        except Exception: continue
                        if np.linalg.norm((np.asarray(sc.o[ob_ + "_pos"]) - tg_)[:2]) > float(os.environ.get("REQR", .05)):
                            if os.environ.get("REQSAVE"):   # 収集専用: 聞き直す時点の正面画像に「まだ領域に入っていない最初の目標」の物の今の位置と置き場を付ける(形式は midgt と同じ)
                                _o, _r, _t = sc.obj, sc.region, sc.tgt; sc.obj, sc.region, sc.tgt = ob_, rg_, tg_; _m = MIDGT; globals()["MIDGT"] = os.environ["REQSAVE"]; midgt(sc, ep * 10 + nrq); globals()["MIDGT"] = _m; sc.obj, sc.region, sc.tgt = _o, _r, _t
                            sc.obj, sc.region = ob_, rg_; sc.o0 = np.asarray(sc.o[ob_ + "_pos"]).copy(); sc.tgt = tg_; prior = np.r_[sc.op(), sc.tgt]; c = Ctx(sc); Q0 = Q0; yth_set(sc, prior)
                            if TYPEF: set_rim(c.T, c.bow)
                            print(f"  REQ t{sc.t} → {ob_} 置き場まで {np.linalg.norm((sc.op() - tg_)[:2]) * 100:.1f}cm", flush=True); break
                X.ROT[:] = [M.hand_yaw(sc.o["robot0_eef_quat"], Q0), Q0]; x, ar = see(sc, prior, sn, c); y = hd(x)
                if DEX or GDL: _op = sc.op(); GDL.append([float(np.linalg.norm((_op - sc.tgt)[:2])) if sc.tgt is not None else 9.0, float(_op[2] - sc.tgt[2]) if sc.tgt is not None else 9.0, float(np.linalg.norm(sc.eef() - _op)), float(sc.o["robot0_gripper_qpos"][0]), float(nrq), float(sc.ok())])
                if RQ:
                    if y[6] > 0: ncl += 1
                    elif ncl >= 10 and rel is None: rel = sc.t
                ta_ = c.T.act(*ar); D.append(np.abs(y - ta_).mean()); XD.append(x); YD.append(np.r_[y, ta_])
                if os.environ.get("TRACE4") and (sc.t % int(os.environ["TRACE4"]) == 0 or np.abs(y - ta_).max() > .5): print(f"  t{sc.t:3d} yaw {X.ROT[0]:+.1f}→{YTH[0]:+.1f} z[見当 {(prior[2] - sc.eef()[2]) * 100:+.1f} 遠 {sn.dbg[2] * 100:+.1f} 本当 {(sc.op()[2] - sc.eef()[2]) * 100:+.1f}] 物-手 {np.round((ar[1] - ar[0]) * 100, 1)} 本当 {np.round((sc.op() - ar[0]) * 100, 1)} 置-手 {np.round((ar[2] - ar[0]) * 100, 1)} 指 {ar[3]:.4f}/{-float(sc.o['robot0_gripper_qpos'][1]):.4f} 持 {int(x[-1]) if HFEAT else '-'} 真置-物 {np.round((sc.tgt - sc.op()) * 100, 1) if sc.tgt is not None else '-'} 頭 {np.round(y[[0, 1, 2, 6]], 2)} 規則 {np.round(ta_[[0, 1, 2, 6]], 2)} 手abs {np.round(sc.eef(), 3)}" + (" 触 " + _con(sc) if os.environ.get("TRACE_CON") else "") + (" 指触 " + _fcon(sc) if os.environ.get("TRACE_FCON") else "") + (" 動mm " + str({k[:14]: round(v * 1000, 1) for k, v in sc.disp.items() if v > .0005}) if os.environ.get("TRACE_DISP") else ""), flush=True)   # ★ 11/10 頭と規則の答えを並べて追う
                u_ = np.asarray(ta_ if os.environ.get("RULE4") else y, float).copy()
                if AEMA: PA = u_[:3].copy() if sc.t == 0 else AEMA * u_[:3] + (1 - AEMA) * PA; u_[:3] = PA   # ★ 11/10 夜 AEMA: 並進の行動だけ指数平均(全課題共通・決定論的な後処理。指と回転はそのまま)
                sc.step(yhold(sc, Q0, u_))   # ★ 11/10 RULE4: 頭が写している規則そのもので動かす(測定専用 = 頭が完全に写せたときの上限)
            if os.environ.get("FXEND"):   # ★ 11/14 測定専用: 終了時の物の位置・置き場・物に触れている物(置いたのに done にならない理由を見る)
                ev_ = getattr(sc.env, "env", sc.env); print(f"  END 物 {np.round(sc.op(), 3)} 置き場 {None if sc.tgt is None else np.round(sc.tgt, 3)} 触 {_con(sc)} done {sc.done} 他 " + " ".join(f"{n[:14]} {np.round(ev_.sim.data.body_xpos[ev_.obj_body_id[n]], 2)}" for n in ev_.obj_body_id if n != sc.obj), flush=True)
            YD_ = np.stack(YD); gd = (YD_[:, 6] > 0) != (YD_[:, 13] > 0); run = mx = 0   # ★ 11/10 頭と規則の指の食い違い(規則は閉じる・頭は開く = n10、逆 = n01、最長の連続)
            for v in gd: run = run + 1 if v else 0; mx = max(mx, run)
            GS = f"指の食い違い {int(gd.sum())}(規則だけ閉じる {int((gd & (YD_[:, 13] > 0)).sum())} 最長 {mx}) 動きの差 {np.abs(YD_[:, :3] - YD_[:, 7:10]).mean():.3f}"
            if os.environ.get("XDUMP"): Path(os.environ["XDUMP"]).mkdir(parents=True, exist_ok=True); np.savez_compressed(Path(os.environ["XDUMP"]) / f"{n[:120]}_{ep}.npz", x=np.stack(XD), y=YD_, g=np.asarray(GDL, np.float32))
            rows.append(sc.row(ep)); rows[-1]["gdiff"] = int(gd.sum()); rows[-1]["gmax"] = mx; rows[-1]["moved"] = {k: round(v, 4) for k, v in sc.disp.items() if v > .001}; print(f"{n[:60]} ep{ep} {GS} 成功 {sc.ok()} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} 最接近 {sc.eemin:.3f} 規則との差 {np.mean(D):.3f} | 累計 {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
        sc.env.close()
    json.dump(rows, open(a.out, "w"), ensure_ascii=False); print(f"EVAL_DONE 成功 {sum(r['success'] for r in rows)}/{len(rows)} 持ち上げ3cm {sum(r['lift'] > .03 for r in rows)} 5cm以内 {sum(r['ee_min'] < .05 for r in rows)} 衝突 {sum(r['collided'] for r in rows)}", flush=True)
if __name__ == "__main__":
    a = X.ap.parse_args(); {"teach": teach, "eval": evaluate}[a.cmd](a)
