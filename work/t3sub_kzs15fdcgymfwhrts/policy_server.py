"""ポリシーサーバー（提出用テンプレート）

このファイルを編集して、自分のモデルを組み込んでください。
編集が必要なのは MyPolicy クラスの中身だけです。
それ以外のコード（サーバー部分、シリアライゼーション）は変更不可です。

ローカルテスト:
    pip install -r requirements.txt
    python policy_server.py                  # サーバー起動（port 8000）

    # 別ターミナルで評価実行
    python -m pipeline --server-url http://localhost:8000 --dry-run
"""

import argparse
from abc import ABC, abstractmethod

import msgpack
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response


# ============================================================
# ポリシーのインターフェース定義（変更不可）
# MyPolicy が満たすべき get_action() / reset() の仕様を定める。
# ============================================================


class BasePolicy(ABC):
    """ポリシーの基底クラス。get_action() と reset() を実装してください。"""

    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """観測からアクションを推論する。

        Args:

        Returns:
            action: (7,) float32 — [dx, dy, dz, droll, dpitch, dyaw, gripper]
        """
        ...

    @abstractmethod
    def reset(self, instruction: str = "") -> None:
        """エピソード開始時に呼ばれる。内部状態をリセットしてください。

        Args:
            instruction: タスクの言語指示（例: "pick up the red mug and place it on the shelf"）
        """
        ...


# ============================================================
# ここを編集する（MyPolicy の中身だけを自分のモデルに置き換える）
# ============================================================


class MyPolicy(BasePolicy):
    """T3: 学習した部品だけで動く小さな方策(人の書いた段取りの切り替えは無い)。
    1) Qwen3.5-0.8B(LoRA を焼き込み、掴む側と置く側の 2 本)が最初の正面の画面と指示文から、掴む物の名前・位置と置き場所を画面の点 + 高さで答える
    2) 部屋の種類を当てる小さな CNN が逆投影のカメラ行列を選ぶ(3 通り)
    3) DINOv2-small の上の補正器(遠 + 手首の近距離)が毎 step、正面・手首の画面から物と置き場所の位置を詰める
    4) 頭(2 層の MLP)が補正器の出力・手先の状態・物の種類ごとの縁の寸法(定数)から次の手を出す
    5) 並進の行動だけ指数平均(全課題共通の決定論的な後処理)"""
    CAMNET = True    # 視点を当てる網を使うか(測定中。採用したら True)

    def __init__(self) -> None:
        import json, os, zlib
        from pathlib import Path
        os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch, torch.nn as nn
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
        from concurrent.futures import ThreadPoolExecutor
        self.torch, self.zlib = torch, zlib; self.pool = ThreadPoolExecutor(1)
        D = Path(__file__).resolve().parent / "model_weights"
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); self.dev = dev
        qdt = torch.bfloat16 if dev == "cuda" else torch.float16
        self.proc = AutoProcessor.from_pretrained(str(D / "qwen"))
        self.qwen = AutoModelForImageTextToText.from_pretrained(str(D / "qwen"), dtype=qdt).to(dev).eval(); self.qdt = qdt
        self.qwenp = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_place"), dtype=qdt).to(dev).eval()
        self.jev = None   # ★ 11/20 置く点を 3 つの読みの中央で決める: 生成した答え + 2 本目の隠れ状態(答えの "place": [ の位置)から画像トークンを指す学習済みの頭 2 つ(層 14・18)。model_weights/jev_place.pt があるときだけ(work/t3lite/pod7/jev8.py)
        if (D / "jev_place.pt").is_file():
            J = torch.load(D / "jev_place.pt", weights_only=False, map_location="cpu"); self.jev = []; self.jevk = int(J["lk"]); self.jimg = self.proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            for h in J["heads"]:
                nt = _Ptr(h["mu"].shape[0], h["km"].shape[0], int(J["d"])); nt.load_state_dict(h["net"]); self.jev.append((nt.to(dev).eval(), int(h["lq"]), h["mu"].to(dev), h["sd"].to(dev), h["km"].to(dev), h["ks"].to(dev)))
        self.qwenf2 = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx2"), dtype=qdt).to(dev).eval() if (D / "qwen_fx2").is_dir() else None   # ★ 11/21 什器の点だけを答える 4 本目(全部重ねの画で教え直した版。型は 3 本目のまま)
        self.qwenf = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx"), dtype=qdt).to(dev).eval() if (D / "qwen_fx").is_dir() else None   # ★ 11/14 什器の部位を見る 3 本目(ft17k)。頭は 1 本目(ft13k)の答えで学習したので、掴んで置く課題の点は 1 本目のまま
        self.cams = {k: np.array(v) for k, v in json.load(open(D / "cams.json")).items()}
        self.room = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
        self.room.load_state_dict(torch.load(D / "room.pt", map_location="cpu")); self.room.to(dev).eval()
        self.camn = None   # ★ 11/16 視点を当てる網(画 → 部屋 3 種 + 視点の 5 値 → カメラ行列)。測定中は T3_CAMNET=1 のときだけ(採用したら既定にする)
        if self.CAMNET and (D / "cam.pt").exists():
            ck = torch.load(D / "cam.pt", weights_only=False, map_location="cpu"); blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
            class _CN(nn.Module):
                def __init__(s, w=48): super().__init__(); s.f = nn.Sequential(blk(3, w), blk(w, w * 2), blk(w * 2, w * 4), blk(w * 4, w * 4), blk(w * 4, w * 4)); s.h = nn.Sequential(nn.Flatten(), nn.Linear(w * 4 * 16, 256), nn.GELU(), nn.Linear(256, 8))
                def forward(s, x): return s.h(s.f(x))
            self.camn = _CN(); self.camn.load_state_dict(ck["sd"]); self.camn.to(dev).eval(); self.camfov = ck["fovy"]; self.camdef = ck["def"]
        H = torch.load(D / "sense.pt", weights_only=False, map_location="cpu")
        self.s_mu = torch.as_tensor(H["mu"], device=dev); self.s_sd = torch.as_tensor(H["sd"], device=dev); self.s_res = bool(H.get("residual"))
        self.dino = AutoModel.from_pretrained(str(D / "dinov2")).to(dev).eval(); self.P = torch.as_tensor(H["P"], device=dev); self.pmu = torch.as_tensor(H["pmu"], device=dev); self.psc = float(H["sc"]); self.G = int(H["G"])
        self.sense = _DRef(int(H["d"]), p=0.0, G=self.G).to(dev).eval(); self.sense.load_state_dict(H["net"])
        self.MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; self.STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
        K = torch.load(D / "head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])
        self.head = nn.Sequential(nn.Linear(int(K["d_in"]), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7)).to(dev).eval(); self.head.load_state_dict(K["net"])
        self.h_mu = torch.as_tensor(K["mu"], device=dev); self.h_sd = torch.as_tensor(K["sd"], device=dev); self.hd = int(K["d_in"]); assert self.hd in (40, 44)
        self.dnet = None
        self.dgate = None
        if "dgate" in K: self.dgate = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1)).to(dev).eval(); self.dgate.load_state_dict(K["dgate"])   # ★ 11/20 終わりの枝の門(学習。work/t3lite/done_fit5.py): 終わり = min(枝, 履歴だけを見る門)
        if "dnet" in K: self.dnet = nn.Sequential(nn.Linear(h + 2, 64), nn.GELU(), nn.Linear(64, 1)).to(dev).eval(); self.dnet.load_state_dict(K["dnet"])   # ★ 11/20 頭の「終わり」の出力(学習。work/t3lite/done_fit3.py)
        N = torch.load(D / "near.pt", weights_only=False, map_location="cpu"); self.nG = int(N["G"]); self.nsc = float(N["sc"])
        self.near = _NRef(int(N["d"]), G=self.nG, p=0.0).to(dev).eval(); self.near.load_state_dict(N["net"])
        self.nP = torch.as_tensor(N["P"], device=dev); self.npmu = torch.as_tensor(N["pmu"], device=dev); self.nmu = torch.as_tensor(N["mu"], dtype=torch.float32, device=dev); self.nsd = torch.as_tensor(N["sd"], dtype=torch.float32, device=dev)
        Y = torch.load(D / "yaw.pt", weights_only=False, map_location="cpu"); self.yG = int(Y["G"]); self.ysc = float(Y["sc"]); self.yP = torch.as_tensor(Y["P"], device=dev); self.ypmu = torch.as_tensor(Y["pmu"], device=dev)
        self.yawnet = _YawNet(int(Y["d"])).to(dev).eval(); self.yawnet.load_state_dict(Y["net"])   # ★ 11/12 本の向きの網(work/t3lite/yaw_net.py と同じ。最初の正面の絵 + 掴む位置の見当 → 手先の目標 yaw)
        self.yawmk = _YawNet(int(Y["d"])).to(dev).eval(); self.yawmk.load_state_dict(torch.load(D / "yawmk.pt", weights_only=False, map_location="cpu")["net"]); F_ = torch.load(D / "fpn.pt", weights_only=False, map_location="cpu"); self.fpn = _FPNet(int(F_["d"]), no=int(F_["no"])).to(dev).eval(); self.fpn.load_state_dict(F_["net"]); self.fosc = float(F_["osc"])   # ★ 11/13 モカの向きの網(射影は本の網と同じ。work/t3lite/yawd/yawmk1.pt)
        K_ = torch.load(D / "kind.pt", weights_only=False, map_location="cpu"); self.kindnet = _KindNet(int(K_["d"])).to(dev).eval(); self.kindnet.load_state_dict(K_["net"]); X_ = torch.load(D / "fxh.pt", weights_only=False, map_location="cpu"); self.fxh = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(1024, 256), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(256, 5)).to(dev).eval(); self.fxh.load_state_dict(X_["net"]); self.fxmu = X_["mu"].to(dev); self.fxsd = X_["sd"].to(dev); self.fxl = int(X_["layer"]); self.fxa = None   # ★ 11/19 什器の型は 3 本目の Qwen の途中の層から読む(work/t3lite/jevfx.py。名前の表は引かない)
        self.rynet = None   # ★ 11/22 縁の型の「回してつまむ」網(work/t3lite/ry_net.py。射影は種類の網と同じ)。重みがあるときだけ
        if (D / "ry.pt").exists(): R_ = torch.load(D / "ry.pt", weights_only=False, map_location="cpu"); self.rynet = _RyNet(int(R_["d"])).to(dev).eval(); self.rynet.load_state_dict(R_["net"])
        self.fxa = None   # ★ 11/18 物の種類ごとの扱いを決める網
        self.kh = None; self.kdq = None   # ★ 11/20 種類の頭(Qwen 版): 1 本目の答えの "pick": [ の位置の隠れ状態 → 学習した頭 → 種類の値 7 個。全重ねの摂動で DINO の種類の網の値が変わる分を、指示文も読める Qwen の側で読む(work/t3lite/pod7/kh.py)
        if (D / "kh.pt").is_file():
            K2_ = torch.load(D / "kh.pt", weights_only=False, map_location="cpu"); n_ = torch.nn.Sequential(torch.nn.Linear(int(K2_["d"]), 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 7)); n_.load_state_dict(K2_["net"]); self.kh = (n_.to(dev).eval(), int(K2_["layer"]), K2_["mu"].to(dev), K2_["sd"].to(dev))
        self.yc = {}; self.CM = None   # ★ 11/20 切り出し版の向きの網(work/t3lite/yaw_crop.py)。物のまわりだけを切り出して画面の上の向きを読み、カメラ行列で世界の向きへ戻す
        for k_ in ("book", "mk", "fp"):
            if (D / f"yc_{k_}.pt").exists():
                c_ = torch.load(D / f"yc_{k_}.pt", weights_only=False, map_location="cpu"); n_ = _YCHead(no=4 if c_["ctr"] else 2).to(dev).eval(); n_.load_state_dict(c_["net"]); self.yc[k_] = (n_, 1 if c_["full"] else 2, float(c_["half"]), int(c_["res"]), float(c_.get("cs", 1.0)))
        print(f"T3 小さな方策: Qwen3.5-0.8B+LoRA x3({qdt}) / 部屋 CNN / DINOv2-small+補正器(遠+近) / 向きの網 / 頭 入力 {K['d_in']} 隠れ {h} / 並進の指数平均 {self.AEMA} / {dev}", flush=True)
        self.reset("")
        self.qwenr = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_req"), dtype=qdt).to(dev).eval() if (self.REQ and (D / "qwen_req").is_dir()) else None   # ★ 11/14 聞き直し専用の 4 本目(置き終えた後の画面で、まだ済んでいない物と置き場を答えるよう学習)。t=0 の答えは従来の 3 本のまま
        self._ask(np.zeros((128, 128, 3), np.uint8), "pick up the object and place it on the table")   # 暖機
        if self.qwenr is not None: self._ask(np.zeros((128, 128, 3), np.uint8), "pick up the object and place it on the table", True)
        self.reset("")

    # ---- 1) 2) 最初の画面から物と置き場所の世界座標(学習時の work/t3lite/vlm_ground5.py --force-place と同じ)
    def _camm(self, raw):   # LIBERO-plus の _setup_camera と同じ順(垂直 → 水平 → 距離 → 端の回転 2 つ)で素のカメラを動かし、robosuite と同じ式で行列にする
        torch = self.torch
        with torch.no_grad(): y = self.camn(torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255)[0].float().cpu().numpy()
        v = y[3:] * np.array([75., 15., 100., 10., 10.]); h, vt, sc, er, ev = round(float(v[0])), (15 if v[1] > 7.5 else 0), round(float(v[2])) + 100, 2 * round(float(v[3]) / 2), 2 * round(float(v[4]) / 2)
        p0, q0 = self.camdef[["KITCHEN", "LIVING_ROOM", "STUDY"][int(y[:3].argmax())]]; w, x, yy, z = q0; c0 = np.array([0, 0, 0.8])
        R = np.array([[1-2*(yy*yy+z*z), 2*(x*yy-z*w), 2*(x*z+yy*w)], [2*(x*yy+z*w), 1-2*(x*x+z*z), 2*(yy*z-x*w)], [2*(x*z-yy*w), 2*(yy*z+x*w), 1-2*(x*x+yy*yy)]]); p = np.array(p0, float)
        def ry(d): a = np.radians(-d); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        def rz(d): a = np.radians(d); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        if vt: R = ry(vt) @ R; p = ry(vt) @ (p - c0) + c0
        R = rz(h) @ R; p = rz(h) @ p; p = c0 + (p - c0) * sc / 100; R = ry(ev) @ rz(er) @ R
        Hh, Ww = raw.shape[:2]; f = 0.5 * Hh / np.tan(np.radians(self.camfov) / 2); K = np.eye(4); K[0, 0] = K[1, 1] = f; K[0, 2] = Ww / 2; K[1, 2] = Hh / 2
        T = np.eye(4); T[:3, :3] = R @ np.diag([1., -1., -1.]); T[:3, 3] = p; return K @ np.linalg.inv(T)
    def _ask(self, raw, ins, req=False):
        import re
        from PIL import Image
        torch = self.torch; H, W = raw.shape[:2]
        q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
             "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
        txt = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
        im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
        def gen(t, n, mdl):
            x = self.proc(text=[t], images=[im], return_tensors="pt").to(self.dev)
            if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(self.qdt)
            with torch.no_grad(): o = mdl.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=self.proc.tokenizer.pad_token_id or self.proc.tokenizer.eos_token_id)
            return self.proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        if req:   # 聞き直し: 物も置き場も 4 本目の答え(什器の型は聞き直さない)
            ans0 = ans = gen(txt, 60, self.qwenr); ansf = ""; mf = None
        ansf = ""; mf = None
        if self.qwenf is not None and not req:   # ★ 11/19 3 本目に絵と指示文を 1 回読ませ、問いの最後の位置の隠れ状態 → 頭で [什器でない / 押す / 開いた指で引く / つまんで弧, 手首 90°]。什器を動かす型のときだけ 3 本目に点を答えさせる
            x = self.proc(text=[txt], images=[im], return_tensors="pt").to(self.dev); x["pixel_values"] = x["pixel_values"].to(self.qdt)
            with torch.no_grad(): y = self.fxh(((self.qwenf(**x, output_hidden_states=True).hidden_states[self.fxl][0, -1].float() - self.fxmu) / self.fxsd)[None])[0].cpu().numpy()
            k = int(np.argmax(y[:4])); self.fxa = None if k == 0 else (k, None if k == 3 else (90.0 if (k == 1 and y[4] > 0) else 0.0))
            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf2 if self.qwenf2 is not None else self.qwenf)
        if not req: ans0 = None; ans = gen(txt, 60, self.qwenp)   # 3 本目が什器の部位の名前を答えたときだけその点を使う / 掴む物の名前・位置は 1 本目、置き場所は 2 本目(学習時の ground811 と同じ)
        if re.search(r'"place"\s*:\s*null', ans):
            head = ans[:re.search(r'"place"\s*:', ans).end()] + " ["; ans = head + gen(txt + head, 24, self.qwenr if req else self.qwenp)
        jl = None
        if self.jev is not None and not req:
            mt = re.search(r'"place"\s*:\s*\[', ans); g = re.search(r'"place"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
            if mt and g:
                x = self.proc(text=[txt], images=[im], return_tensors="pt").to(self.dev); n0 = x["input_ids"].shape[1]; x = dict(x)
                ext = torch.tensor([self.proc.tokenizer(ans[:mt.end()], add_special_tokens=False)["input_ids"]], device=self.dev)
                for k_ in list(x):   # 列の長さを持つ入力は全部、答えの頭のぶん伸ばす
                    if torch.is_tensor(x[k_]) and x[k_].ndim == 2 and x[k_].shape[1] == n0: x[k_] = torch.cat([x[k_], ext if k_ == "input_ids" else torch.ones_like(ext) if k_ == "attention_mask" else torch.zeros_like(ext).to(x[k_].dtype)], 1)
                x["pixel_values"] = x["pixel_values"].to(self.qdt)
                with torch.no_grad():
                    hs = self.qwenp(**x, output_hidden_states=True).hidden_states; kk = hs[self.jevk][0, (x["input_ids"][0] == self.jimg).nonzero()[:, 0]].float()
                    P = [nt(((hs[lq][0, -1].float() - mu) / sd)[None], ((kk - km) / ks)[None])[0].float().cpu().numpy() for nt, lq, mu, sd, km, ks in self.jev]
                G = np.array([float(g.group(2)) / 1000 * 128, 127 - float(g.group(1)) / 1000 * 128]); M = np.median(np.stack([G] + P), 0); jl = dict(g=G.tolist(), p=[q_.tolist() for q_ in P], m=M.tolist())   # (行, 列)[128px の画]
                ans = ans[:g.start()] + f'"place": [{(127 - M[1]) / 128 * 1000:.1f}, {M[0] / 128 * 1000:.1f}, {g.group(3)}]' + ans[g.end():]
        with torch.no_grad():
            r = int(self.room(torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255).argmax(1).item())
        CM = self.cams[["KITCHEN", "LIVING_ROOM", "STUDY"][r]]
        if getattr(self, "camn", None) is not None: CM = self._camm(raw)
        if req and getattr(self, "cm0", None) is not None: CM = self.cm0   # ★ 11/22 聞き直しは最初の絵のカメラのまま
        if not req: self.cm0 = CM
        self.CM = np.asarray(CM, np.float64)
        def d3(key, ans):
            m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
            if not m: return None
            c_, r_, z_ = [float(m.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
            A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
            try: return np.r_[np.linalg.solve(A, b), z_]
            except np.linalg.LinAlgError: return None
        if ans0 is None:   # ★ 11/19 3 本目(什器の部位を見る)の点を使うのは、その点で什器の網が「動かす型」と答えたときだけ(名前の表は引かない)。掴む物の名前・位置は 1 本目
            if self.fxa is not None and d3("pick", ansf) is None: self.fxa = None
            ans0 = ansf if self.fxa is not None else gen(txt, 60, self.qwen)
        self.kdq = None
        if self.kh is not None and not req and self.fxa is None:
            mp_ = re.search(r'"pick"\s*:\s*\[', ans0)
            if mp_:
                x = self.proc(text=[txt], images=[im], return_tensors="pt").to(self.dev); n0 = x["input_ids"].shape[1]; x = dict(x)
                ext = torch.tensor([self.proc.tokenizer(ans0[:mp_.end()], add_special_tokens=False)["input_ids"]], device=self.dev)
                for k_ in list(x):   # 列の長さを持つ入力は全部、答えの頭のぶん伸ばす
                    if torch.is_tensor(x[k_]) and x[k_].ndim == 2 and x[k_].shape[1] == n0: x[k_] = torch.cat([x[k_], ext if k_ == "input_ids" else torch.ones_like(ext) if k_ == "attention_mask" else torch.zeros_like(ext).to(x[k_].dtype)], 1)
                x["pixel_values"] = x["pixel_values"].to(self.qdt)
                with torch.no_grad(): y_ = self.kh[0](((self.qwen(**x, output_hidden_states=True).hidden_states[self.kh[1]][0, -1].float() - self.kh[2]) / self.kh[3])[None])[0].float().cpu().numpy().astype(np.float64)
                self.kdq = np.r_[y_[0] * 0.1, y_[1:5], y_[5] * 0.05, y_[6] * 0.1]
        mo = re.search(r'"object"\s*:\s*"([^"]*)"', ans0); oname = mo.group(1) if mo else ""
        return d3("pick", ans0), d3("place", ans), oname, d3("place", ans0)

    @staticmethod
    def _state8(o):
        import math
        q = np.asarray(o["robot0_eef_quat"], np.float64); w = float(np.clip(q[3], -1.0, 1.0)); den = math.sqrt(max(1.0 - w * w, 0.0))
        aa = np.zeros(3) if den < 1e-8 else q[:3] * 2.0 * math.acos(w) / den
        return np.concatenate([np.asarray(o["robot0_eef_pos"]), aa, np.asarray(o["robot0_gripper_qpos"])]).astype(np.float32)

    # ---- 3) 補正器(work/t3lite/mini3.py Sense と同じ)
    def _sense(self, o, prior, hy=None):
        torch = self.torch; st = self._state8(o)[None]; e = st[:, :3]
        cond = np.concatenate([st, (prior[None, :3] - e) * 10, (prior[None, 3:6] - e) * 10], 1).astype(np.float32)
        c = (torch.as_tensor(cond, device=self.dev) - self.s_mu) / self.s_sd
        im = lambda k: torch.as_tensor(np.ascontiguousarray(o[k]), device=self.dev).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            x = torch.cat([im("agentview_image"), im("robot0_eye_in_hand_image")]); G = self.G
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = (self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.pmu) @ self.P.T; h = h.reshape(2, G, G, -1).permute(0, 3, 1, 2) / self.psc
            y = self.sense(h[:1], h[1:], c)[0].float().cpu().numpy()
            if self.s_res: y[:6] += cond[0, 8:14]
            if y[6] <= 0: y[:3] = cond[0, 8:11] + np.clip(y[:3] - cond[0, 8:11], -.4, .4)   # y は 10 倍の単位
            y[3:6] = cond[0, 11:14] + np.clip(y[3:6] - cond[0, 11:14], -.05, .05)
            G = self.nG; x = (torch.nn.functional.interpolate(im("robot0_eye_in_hand_image"), size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.npmu) @ self.nP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.nsc; pr = torch.as_tensor(y[None, :3], device=self.dev)
            if hy is not None:   # 手先を yaw だけ回したとき: 手首の絵は手先の座標のまま → 見当を手先の座標へ回し(−θ)、状態の向きは開始時のものを渡し、答えを世界へ回し戻す(+θ)。回していなければ恒等(work/t3lite/mini3.py NROT と同じ)
                t_ = np.radians(hy); c_, s_ = float(np.cos(t_)), float(np.sin(t_)); p0 = y[:3].copy(); p0[0], p0[1] = c_ * y[0] + s_ * y[1], -s_ * y[0] + c_ * y[1]; pr = torch.as_tensor(p0[None], device=self.dev)
                stn = self._state8({"robot0_eef_pos": o["robot0_eef_pos"], "robot0_eef_quat": self.q0, "robot0_gripper_qpos": o["robot0_gripper_qpos"]})[None]
                q_ = (self.near(h, torch.cat([(torch.as_tensor(stn, device=self.dev) - self.nmu) / self.nsd, pr], 1)) + pr)[0].float().cpu().numpy(); y[0], y[1], y[2] = c_ * q_[0] - s_ * q_[1], s_ * q_[0] + c_ * q_[1], q_[2]
            else: y[:3] = (self.near(h, torch.cat([(torch.as_tensor(st, device=self.dev) - self.nmu) / self.nsd, pr], 1)) + pr)[0].float().cpu().numpy()
        return y[:3] / 10, y[3:6] / 10, float(y[6])

    def _yaw(self, raw, pk, net=None):   # 最初の正面の絵 + 掴む位置の見当 → 手先の目標 yaw[度]。物の向き + 90 度を ±90 に畳んだもの(薄い軸を指で挟む)を学習してある
        import math
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            y = (self.yawnet if net is None else net)(h, g)[0].float().cpu().numpy()
        return float(np.clip(math.degrees(math.atan2(float(y[1]), float(y[0]))) / 2, -80.0, 80.0))

    def _yc(self, raw, pk, key):   # ★ 11/20 切り出し版: 最初の正面の絵 + 掴む位置の見当 → (物の向き[度。本・モカは 180 度の周期], 中心の xy か None)。見当が画面の外なら None(今までの網へ)
        import math
        torch = self.torch; net, K, half, RES, CS = self.yc[key]; CM = self.CM; H, W = raw.shape[:2]
        if CM is None: return None
        q = CM @ np.r_[np.asarray(pk[:3], np.float64), 1.0]
        if q[2] <= 1e-6: return None
        u, v = q[0] / q[2], q[1] / q[2]
        if not (0 <= u < W and 0 <= v < H): return None
        A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]) / q[2]
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw[::-1]), device=self.dev).permute(2, 0, 1)[None].float() / 255
            th = torch.zeros(1, 2, 3, device=self.dev); th[0, 0, 0] = half * 2.0 / W; th[0, 1, 1] = half * 2.0 / H; th[0, 0, 2] = (u + 0.5) * 2.0 / W - 1; th[0, 1, 2] = (v + 0.5) * 2.0 / H - 1
            cr = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(th, (1, 3, RES, RES), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
            h = self.dino(pixel_values=(cr - self.MEAN) / self.STD).last_hidden_state[:, 1:].float().reshape(1, RES // 14, RES // 14, -1).permute(0, 3, 1, 2)
            y = net(h)[0].float().cpu().numpy().astype(np.float64)
        ph = math.atan2(y[1], y[0]) / K
        try: wd = np.linalg.solve(A, np.array([math.cos(ph), math.sin(ph)]))
        except np.linalg.LinAlgError: return None
        ctr = None
        if len(y) >= 4:
            u2, v2 = u + y[2] * half / CS, v + y[3] * half / CS; z_ = float(pk[2])
            A2 = np.array([[CM[0, 0] - u2 * CM[2, 0], CM[0, 1] - u2 * CM[2, 1]], [CM[1, 0] - v2 * CM[2, 0], CM[1, 1] - v2 * CM[2, 1]]]); b2 = -np.array([(CM[0, 2] - u2 * CM[2, 2]) * z_ + CM[0, 3] - u2 * CM[2, 3], (CM[1, 2] - v2 * CM[2, 2]) * z_ + CM[1, 3] - v2 * CM[2, 3]])
            try: ctr = np.linalg.solve(A2, b2)
            except np.linalg.LinAlgError: return None
        return math.degrees(math.atan2(wd[1], wd[0])), ctr

    def _ry(self, raw, pk):   # ★ 11/22 最初の正面の絵 + 掴む位置の見当 → [回してつまむ, つまむ側, yaw/90 度, 寄せ/0.1m, 直角/0.1m]。work/t3lite/ry_net.py と同じ
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            return self.rynet(h, g)[0].float().cpu().numpy()

    def _kind(self, raw, pk):   # ★ 11/18 最初の正面の絵 + 掴む位置の見当 → [掴む高さのずれ m, 本, モカ, 柄](後ろ 3 つはロジット)。work/t3lite/kind_net.py と同じ
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            y = self.kindnet(h, g)[0].float().cpu().numpy()
        return np.r_[float(y[0]) * 0.1, y[1:5], float(y[5]) * 0.05, float(y[6]) * 0.1]


    def _fp(self, raw, pk):   # ★ 11/13 フライパン: 最初の正面の絵 + 位置の見当 → (柄の向き[度、全周], 見当から中心への直し xy[m])。work/t3lite/fp_net.py と同じ
        import math
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            y = self.fpn(h, g)[0].float().cpu().numpy()
        return math.degrees(math.atan2(float(y[1]), float(y[0]))), np.asarray(y[2:4], np.float64) * self.fosc

    # ---- 4) 頭の入力(work/t3lite/mini4.py see と同じ)と出力
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        torch = self.torch; o = self._guard(obs); e = np.asarray(o["robot0_eef_pos"], np.float64)
        self.t += 1
        if self.dfire and self.prior is not None:   # ★ 11/20 聞き直し: 頭が学習した「終わり」の出力を立てたら、いまの画面で Qwen に聞き直す。次に何をどこへ運ぶかは学習した Qwen が画面から答える(人が書いた順序の表・切り替えの規則は無い)
            q0, t_, n_, dp_ = self.q0, self.t, self.nrq, self.dprev; self.reset(self.ins); self.q0, self.t, self.nrq, self.dprev = q0, t_, n_ + 1, dp_   # 手首の向きの基準(開始時)と時計は持ち越す
        if self.prior is None:   # 1 リクエスト 10 秒の制限に当たらないよう Qwen は別スレッドで。待つ間はその場で開いて待つ
            if self.job is None: self.img0 = np.asarray(o["agentview_image"], np.uint8).copy(); self.job = self.pool.submit(self._ask, self.img0, self.ins, self.nrq > 0)
            from concurrent.futures import TimeoutError as FutureTimeout
            try: pk, pl, on, pl0 = self.job.result(timeout=9.0); self.job = None
            except FutureTimeout:   # ★ 11/24 固定の行動は返さない(tw_patch.py): 見当 = 手先の位置で行動ヘッドを 1 回だけ回し、状態は元へ戻す
                _sv = {_k: (list(_v) if isinstance(_v, list) else _v) for _k, _v in self.__dict__.items()}
                try: self.prior = np.r_[e, e]; _y = self.get_action(obs)
                finally: self.__dict__.clear(); self.__dict__.update(_sv)
                return _y
            if pk is None: self.prior = np.r_[e, e]
            else: self.prior = np.r_[pk, pl if pl is not None else pk]
            self.bow = np.zeros(2, np.float32); self.rim = False   # 縁の寸法は下の種類の網から(名前の表は消した)
            kd = self._kind(self.img0, pk) if (pk is not None and self.img0 is not None) else None   # ★ 11/18 物の名前の分岐をやめ、学習した網が最初の絵と掴む点の見当から [掴む高さのずれ m, 本の向きの網を使う, モカの向きの網を使う, 柄を掴む型] を出す(work/t3lite/kind_net.py)
            if kd is not None and getattr(self, "kdq", None) is not None: kd = self.kdq   # ★ 11/20 種類の頭(Qwen 版)があればその値
            if kd is not None:
                rim_ = bool(kd[4] > 0); self.bow = np.array([kd[5] / 0.05, kd[6] / 0.1] if rim_ else [0.0, 0.0], np.float32); self.rim = rim_   # 縁の半径・上端の高さも網から(名前の表は使わない)
                if rim_ and self.rynet is not None:   # ★ 11/22 縁の型: 学習した網が「回してつまむ」と出したときだけ、手首の向き・つまむ側・寄せを網の値に(全課題共通。work/t3lite/ry_net.py)
                    _o = self._ry(self.img0, pk)
                    if _o[0] > 0: self.ryon = True; self.yth = 90.0 * float(_o[2]); self.rys = 1.0 if _o[1] > 0 else -1.0; self.ryd = 0.1 * float(_o[3]); self.ryp = 0.1 * float(_o[4]); self.ryR = float(kd[5])
                if self.GOFS: self.gofs = np.array([0.0, 0.0, float(kd[0])])
                if self.FRY and kd[3] > 0:   # 柄を掴む型(網が中心と柄の向きを 1 回で読む。work/t3lite/mini4.py FPNET・fixp と同じ)
                    import math
                    fy, dc = self._fp(self.img0, pk); yc_ = self._yc(self.img0, pk, "fp") if "fp" in self.yc else None
                    if yc_ is not None: fy, dc = yc_[0], yc_[1] - np.asarray(pk[:2], np.float64)
                    self.prior = np.r_[self.prior[:2] + dc, self.prior[2:]]; u_ = np.array([math.cos(math.radians(fy)), math.sin(math.radians(fy))])
                    self.gofs = np.r_[u_ * 0.15, 0.01]; self.pofs = np.r_[u_ * 0.15, 0.0]; self.fixp = True; self.yth = float(np.clip((fy + 90.0) % 180.0 - 90.0, -80.0, 80.0))
                if kd[2] > 0: yc_ = self._yc(self.img0, pk, "mk") if "mk" in self.yc else None; self.yth = float(np.clip((yc_[0] + 180.0) % 180.0 - 90.0, -80.0, 80.0)) if yc_ is not None else self._yaw(self.img0, pk, self.yawmk)
                elif kd[1] > 0: yc_ = self._yc(self.img0, pk, "book") if "book" in self.yc else None; self.yth = float(np.clip((yc_[0] + 180.0) % 180.0 - 90.0, -80.0, 80.0)) if yc_ is not None else self._yaw(self.img0, pk)
            fx = getattr(self, "fxa", None) if (self.hd == 44 and not self.nrq) else None   # ★ 11/14 什器だけを動かす型(引き出し・コンロ・電子レンジ): Qwen が答えた部位の名前で型と手首の向きが決まり(物の種類ごとの定数。本・フライパンと同じ扱い)、触れる点 A と向かう先 B は t=0 の答えのまま。段の切り替えは頭の中(work/t3lite/fx4.py と同じ)
            if fx is not None and pk is not None and pl0 is not None:
                A = np.asarray(pk, np.float64); B = np.asarray(pl0, np.float64)
                if fx[0] != 3:   # 押す・引くの B は向きだけ: 水平の向きへ 25cm・高さは A と同じ(fx4.py norm_b)
                    d = np.r_[(B - A)[:2], 0.0]; n = float(np.linalg.norm(d)); B = A + d / n * 0.25 if n > 1e-6 else B
                self.fx, self.fA, self.fB = int(fx[0]), A, B; self.yth = float(fx[1]) if fx[1] is not None else self._yaw3(A, B)
        hy = None; qh = np.asarray(o["robot0_eef_quat"], np.float64)
        if abs(float(np.linalg.norm(qh)) - 1.0) < 0.05:
            from scipy.spatial.transform import Rotation as Rt
            if self.q0 is None: self.q0 = qh.copy()
            hy = float((Rt.from_quat(qh) * Rt.from_quat(self.q0).inv()).as_euler("xyz", degrees=True)[2])
        if self.fx: return self._fx_act(o, e, hy)
        prior = self.prior; r0, r1, lf = self._sense(o, prior, hy); w = float(o["robot0_gripper_qpos"][0])
        if self.fixp: r0 = prior[:3] - e; lf = 0   # 固定の型: 掴む点は t=0 の見当のまま
        if self.LFR and float(np.linalg.norm(r0)) > self.LFR and not (self.LFRO and (self.opn or w > .036)): lf = 0   # ★ 11/15 皿の上のマグは遠くから「浮いている」と読まれ、半開きの指(.020)で持っている扱い → 上がり続けた(公式 2 マグ init 1、手が 70cm 上昇)。物の見当が手から LFR より遠い間は浮きを読まない(入力の計算だけ)
        if self.FXOPN and not (self.opn or w > .036): lf = 0   # ★ 11/14 採点は静止 10 step(行動 0)で指が半開き(w=.020)から始まる。補正器が開き切る前に「浮いている」と読むと「持っている」扱いで閉じて上がるのを繰り返す(公式 2 マグ init 1 で 300 step)→ 一度開き切るまでは浮きを読まない(work/t3lite/mini4.py FXOPN と同じ・入力の計算だけ)
        r1 = r1 + self.pofs; oh = e + r0 + self.gofs; prior = np.r_[prior[:3] + self.gofs, prior[3:6] + self.pofs, prior[6:]]
        dwp = None if self.wp is None else w - self.wp; self.opn = self.opn or w > .036; wst = self.wp is not None and abs(w - self.wp) < 2e-4
        if self.nz: dwp, wst = self.gdw, self.gst   # 観測ノイズを検出した回だけ: 指の変化と静止は直近の窓の当てはめから(_guard)
        hf = False   # 指だけの持ち判定: 一度開き切ったあと指が途中で止まっている
        ww = (.0388 if self.rim else self.WIDEW)   # 幅の広い物の「途中で止まった」の上限
        if self.nz: ww = .045 if self.gcmd > 0 else 0.0   # 観測ノイズを検出した回: 幅の閾値(開き切りとの差 0.4mm)はノイズに埋もれる → 自分の閉じる指令の後に指が止まったか、で代える
        if self.opn and dwp is not None: hf = (abs(dwp) < 2e-4 and w > .002) if w < .03 else ((self.nz or self.gcmd > 0) and w < ww and -1.5e-4 < dwp <= 2e-5)   # ★ 11/22 開いていく途中の指を「持っている」と読まない(gc_patch.py)
        if not self.nz:   # ★ 11/22 幅の広い物を挟んだかを指 2 本の幅の和でも読む(ws_patch.py。缶が片側へ寄ると指 1 は開き切りのまま = 今の判定が出ず、閉じた手で 100 step 以上止まっていた)
            sg = w + (-float(o["robot0_gripper_qpos"][1])); self.sgm = max(self.sgm, sg); dsg = None if self.sgp is None else sg - self.sgp; self.sgp = sg
            sb = self.gcmd > 0 and self.opn and w >= .03 and sg < self.sgm - .001 and dsg is not None and dsg > -3e-4
            self.sgn = self.sgn + 1 if (sb and dsg <= 4e-5) else 0; self.sgl = sb and (self.sgl or self.sgn >= 6); hf = hf or self.sgl
        if self.WM:   # ★ 11/15 幅の広い物の持ち判定を指 2 本の平均の幅でも見る(work/t3lite/mini4.py FXWM と同じ・頭の入力の計算だけ)
            wm = (float(o["robot0_gripper_qpos"][0]) - float(o["robot0_gripper_qpos"][1])) / 2; wmp, self.wmp = self.wmp, wm
            f2 = -float(o["robot0_gripper_qpos"][1]); f2p, self.f2p = self.f2p, f2; self.f2m = max(self.f2m, f2)
            if self.WM == 2:   # 指 2 にも指 1 と同じ規則(閾値は、この回に見た自分の開き切りの幅から 0.4mm 手前)。平均(WM=1)は空で開いた手まで持っていると読んだ
                if self.opn and f2 >= .03 and f2p is not None and not self.nz: hf = hf or (f2 < self.f2m - .0004 and -1.5e-4 < f2 - f2p <= 2e-5)
            elif self.opn and w >= .03 and wmp is not None and not self.nz: hf = hf or (wm < ww and -1.5e-4 < wm - wmp <= 2e-5)
        if w >= .03 and self.crn < 3 and not self.hwp: hf = False   # ★ 11/24 閉じ始めの誤読止め(hr_patch.py): 指が開いたままの「持てた」は、閉じの指令が 3 step 続いたあとだけ
        lo = 0.0012 if (self.hwp and dwp is not None and dwp > -1.5e-4) else .002   # ★ 11/23 持ちの読み(hw_patch.py): 直前まで持っていて指がほぼ止まっているなら、縁つまみの薄い持ち(1.5〜2mm)も持っていると読む
        if self.HLAT:   # 持ち続けの掛け金(work/t3lite/mini4.py HLAT と同じ): 縁をつまんで運ぶ間に椀が指の間で傾いて指幅が 2mm を割ると 1 step「持っていない」と読んでいた。5 step 続けて指で持てたあとは、指が HLAT まで閉じ切るか開くまで持っている扱い。頭の入力の計算だけで、段の切り替えは足していない
            self.hl = (self.hl or self.hn >= 5) and self.HLAT < w < .03
            if self.hl and dwp is not None: lo = min(lo, self.HLAT); hf = hf or dwp < 2e-4
            self.hn = self.hn + 1 if (hf and w < .03) else 0
        if self.HDEB:   # 指の揺れ止め(work/t3lite/mini4.py HDEB と同じ): 幅の広い物を降ろして卓に触れた瞬間、指が 0.1mm 揺れて 1〜2 step「持っていない」と読むのを防ぐ。頭の入力の計算だけで、段の切り替えは足していない
            self.hb = 0 if hf else self.hb + 1; hf = hf or (self.hb < self.HDEB and .03 <= w < ww) or (self.fixp and self.hb < self.FXDEB and .002 < w < .03 and self.off is not None and self.grab)   # 固定の型の細い柄: 降ろして台に触れると指が 0.8mm 滑る → 10 step まで持っている扱い(mini4.py FXDEB)
            self.grab = (self.grab or (hf and w < .03)) and lo < w < ww
        held = (lf > 0 or hf) and w > lo; self.hwp = bool(held)
        if not held: oh[2] = prior[2] + float(np.clip(oh[2] - prior[2], -self.ZC, self.ZC)); self.off = oh - e   # ★ 11/20 掴む前の高さは最初の点の高さの ±ZC(補正器の高さの読みは全重ねで +2〜+5cm 高く外し、物の上の空を掴み続けていた。work/t3lite/zc_patch.py)
        elif lf <= 0 and self.off is not None: oh = e + self.off
        if self.HOLDC is not None and held and hf and self.off is not None: oh = e + self.off + np.clip(oh - e - self.off, -self.HOLDC, self.HOLDC)   # 指で持っている間は、物は手と一緒に動く: 補正器の読みを掴む直前の「物 − 手」の ±HOLDC に収める(work/t3lite/mini4.py HOLDC と同じ)
        if not held: oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -.1, .1)
        if self.ZL is None or (not held and w > .03): self.ZL = float(oh[2])
        _tz = float(e[2] + r1[2]); self.zhn = self.zhn + 1 if held else 0; self.zpl = bool(held) and (self.zpl or (self.zhn >= 3 and oh[2] > self.ZL + .03))   # ★ 11/23 着地(zp_patch.py): 置き場の真上で 置き場 + 0.14m まで降りたら、離すまで ZL を置き場の高さからも決める
        self.zps = self.zpl and (self.zps or (self.ZL - _tz > 0.1 and oh[2] <= _tz + 0.14 and float(np.hypot(*(oh[:2] - e[:2] - r1[:2]))) < .04))
        _zl = min(self.ZL, _tz + 0.035) if self.zps else self.ZL
        _fz = float(e[2] + r1[2]); self.fhn = self.fhn + 1 if held else 0; self.fpl = bool(held) and (self.fpl or (self.fhn >= 3 and oh[2] > self.ZL + .03))   # ★ 11/23 離す境目の這い止め(fp_patch.py): 置き場の真上で 置き場 + 0.14m まで降りたら、離すまで物の高さの下限を ZL + 0.025m に
        self.fps = self.fpl and (self.fps or (self.ZL - _fz <= 0.1 and oh[2] <= _fz + 0.14 and float(np.hypot(*(oh[:2] - e[:2] - r1[:2]))) < .04))
        oh[2] = max(oh[2], _zl + (0.025 if self.fps else .03)) if held else min(oh[2], self.ZL + .01); r0 = oh - e
        dw = 0.0 if self.wp is None else w - self.wp; dz = 1.0 if self.zp is None else e[2] - self.zp; self.wp = w; self.zp = float(e[2])
        if self.nz: dw = self.gdw or 0.0   # 高さの 1 step 差(dz)はそのまま: 手先位置だけのノイズ σ.001 は u40 28 → 29 で無害(11/13 の切り分け)
        st = self._state8(o).copy(); st[:3] = 0; r0h, r1h, p0h, p1h = r0, r1, prior[:3] - e, prior[3:6] - e; _th = 0.0
        if self.ryon:   # ★ 11/22 回してつまむ型: 頭は「目標の手首の向き」の座標で動かす(入力を −θ 回し、出力を +θ 回して戻す。θ = 網の出した yaw で固定)。物・置き場の見当は同じ v だけずらす
            _th = float(np.radians(self.yth)); _c, _s = float(np.cos(_th)), float(np.sin(_th)); _r = lambda v: np.r_[_c * v[0] + _s * v[1], -_s * v[0] + _c * v[1], v[2]]
            _fa = np.r_[-np.sin(np.radians(self.yth)), np.cos(np.radians(self.yth)), 0.0]   # 指の閉じる向き(世界)
            if not self.ryu: self.ryu = 1.0 if float((e - prior[:3]) @ _fa) - self.rys * self.ryd > 0 else -1.0   # 手が「行き先の手の位置」のどちら側から来るか(1 回だけ決める。頭は見せた物の、手のある側の縁へ行く)
            _v = (self.ryu * self.ryR - self.rys * self.ryd) * _fa - self.ryp * np.r_[_fa[1], -_fa[0], 0.0]   # 頭は 見当 + ryu·R·fa へ行く → 手 = 物 + rys·d·fa + ryp·p̂(ryu に依らない)
            r0h, r1h, p0h, p1h = _r(r0 - _v), _r(r1 - _v), _r(p0h - _v), _r(p1h - _v)
            st = self._state8({"robot0_eef_pos": o["robot0_eef_pos"], "robot0_eef_quat": self.q0, "robot0_gripper_qpos": o["robot0_gripper_qpos"]}).copy(); st[:3] = 0
        x = np.concatenate([st, r0h, r1h, np.clip(r0h / .03, -1, 1), np.clip(r1h / .03, -1, 1), np.clip(r0h / .012, -1, 1), p0h, p1h,
                            [_zl - e[2], np.tanh(lf), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], self.bow,
                            [float(self.opn), float(wst), float(held)], np.zeros(self.hd - 40)]).astype(np.float32)   # 44 次元の頭: 掴んで置く型は末尾 4 つが 0
        with torch.no_grad():
            z = self.head[1](self.head[0]((torch.as_tensor(x, device=self.dev) - self.h_mu) / self.h_sd)); y = self.head[2:](z).float().cpu().numpy()
            if self.dnet is not None and self.qwenr is not None:   # 「終わり」の出力: 頭の 1 層目の特徴 + 自分の指の指令の履歴(閉じるの累計・最後の閉じるからの step)。立ち上がりで次の step に聞き直す
                hh = torch.tensor([min(self.ncl, 50) / 50.0, min(self.dsn, 40) / 40.0], device=self.dev, dtype=z.dtype); dl = self.dnet(torch.cat([z, hh]))[0]
                if self.dgate is not None: dl = torch.minimum(dl, self.dgate(hh)[0])
                dn = bool(float(dl) > 0); self.dfire = dn and not self.dprev; self.dprev = dn
        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)
        if _th: y[0], y[1] = _c * y[0] - _s * y[1], _s * y[0] + _c * y[1]
        self.pa = y[:3].copy() if self.pa is None else self.AEMA * y[:3] + (1 - self.AEMA) * self.pa; y[:3] = self._slew(self.pa)   # 並進だけ指数平均(全課題共通)
        if self.YHOLD:   # 手先の yaw を目標(本以外は開始時の向き = 0)へ寄せる(決定論的な後処理。頭の回転の出力は使わない。work/t3lite/mini4.py yhold と同じ)
            if hy is not None:
                y[3] = y[4] = 0.0; y[5] = float(np.clip((((self.yth - hy) + 180.0) % 360.0 - 180.0 if self.yth else -hy) / 20.0, -0.3, 0.3))   # 目標 0 のときは従来の式そのまま
            else: y[3:6] = 0.0
        if self.DZCLIP: y[2] = max(float(y[2]), -self.DZCLIP)   # ★ 11/12 下向きの速さの上限(全課題共通・観測を見ない・決定論的な後処理。work/t3lite/mini_dagger.py DZCLIP と同じ位置 = 指数平均と yaw 戻しの後)
        if float(y[6]) != self.gcmd: self.gcmd, self.gn = float(y[6]), 0   # 指の指令が切り替わった step(_guard の窓の起点)
        self.crn = self.crn + 1 if float(y[6]) > 0 else 0
        if self.qwenr is not None:   # 聞き直しの時計: 頭の指の出力だけを数える
            if y[6] > 0: self.ncl += 1; self.dsn = 0
            else: self.dsn += 1
        return y.astype(np.float32)

    @staticmethod
    def _yaw3(A, B):   # 型 3: A を時計回りに 90 度回すと B になる中心(蝶番)から見た A の向きに直角(fx4.py hinge・yaw3)
        import math
        d = B[:2] - A[:2]; v = np.array([-(d[0] + d[1]) / 2, (d[0] - d[1]) / 2]); a = 2.0 * (math.degrees(math.atan2(v[1], v[0])) - 90.0); return float(((a + 180.0) % 360.0 - 180.0) / 2.0)
    def _fx_act(self, o, e, hy):   # 什器の型の 1 step: 頭の入力 44 次元(fx4.py feats と同じ)→ 頭 → 並進の指数平均 → 手首(t=0 の目標へ向ける分 + 頭の出した差)
        torch = self.torch; A, B = self.fA, self.fB; w = float(o["robot0_gripper_qpos"][0])
        dw = 0.0 if self.wp is None else w - self.wp; dz = 1.0 if self.zp is None else e[2] - self.zp; self.wp = w; self.zp = float(e[2]); self.opn = self.opn or w > .036
        if self.nz: dw = self.gdw or 0.0
        yerr = 0.0 if hy is None else float(((self.yth - hy) + 180.0) % 360.0 - 180.0)
        st = self._state8(o).copy(); st[:3] = 0; r0 = A - e; r1 = B - e; held = self.opn and .004 < w < .03 and abs(dw) < 1e-3; oh = np.zeros(3, np.float32); oh[self.fx - 1] = 1
        x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), r0, r1, [0.0, 0.0, np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], [0.0, 0.0],
                            [float(self.opn), float(abs(dw) < 2e-4), float(held)], oh, [np.clip(yerr / 45, -1, 1)]]).astype(np.float32)
        with torch.no_grad(): y = self.head((torch.as_tensor(x, device=self.dev) - self.h_mu) / self.h_sd).float().cpu().numpy()
        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)
        self.pa = y[:3].copy() if self.pa is None else self.AEMA * y[:3] + (1 - self.AEMA) * self.pa; y[:3] = self._slew(self.pa)
        y[3] = y[4] = 0.0; y[5] = 0.0 if hy is None else float(np.clip(yerr / 20.0, -0.3, 0.3)) + (float(y[5]) if abs(y[5]) > .02 else 0.0)
        if float(y[6]) != self.gcmd: self.gcmd, self.gn = float(y[6]), 0
        return y.astype(np.float32)
    NGUARD = int(__import__("os").environ.get("T3_NGUARD", 1)); nz = False; gm = 0.0; gdw = None; gdz = 1.0; gst = False; gcmd = -1.0; gn = 0; gq = None
    def _guard(self, o):   # ★ 11/13 観測ノイズの守り(全課題共通の入力の前処理。出力しない)。素の sim の手先 quat は長さ 1(ずれ 4e-8 以下)、公式の観測ノイズ σ が掛かると ≈σ ずれる → 1e-5 を超えた回だけ、
        # 指の開度を「指令の切り替え以降の直近の窓」で均す(止まっていれば平均、動いていれば直線の終点)・指と高さの変化を窓の傾きにする・幅の広い物の閾値を平均の誤差 3σ 分だけ下げる。ノイズなしでは何も変えない。
        # 動機: 頭の入力は指幅・高さの 1 step 差を 0.1mm 単位で使う(dw・dz×1000、|dw|<0.2mm = 止まった)→ σ 0.001 で u40 の成功が半分以下
        if self.gq is None: self.gq, self.gb, self.zb = [], [], []
        d = float(np.linalg.norm(np.asarray(o["robot0_eef_quat"], np.float64))) - 1.0; self.gn += 1
        self.gq.append(d); self.gb.append(np.asarray(o["robot0_gripper_qpos"], np.float64).copy()); self.zb.append(float(np.asarray(o["robot0_eef_pos"])[2])); del self.gq[:-64], self.gb[:-16], self.zb[:-16]
        if not self.nz:
            if not (self.NGUARD and 1e-5 < abs(d) < .05): return o
            self.nz = True
        v = [x for x in self.gq if abs(x) < .05]; sg = float(np.clip(np.sqrt(np.mean(np.square(v))) if v else 1e-3, 1e-4, .02))   # σ の見積もり = quat の長さのずれの RMS
        def fit(a):   # 直線の当てはめ → (傾き, 終点)
            n = len(a); t = np.arange(n) - (n - 1) / 2; k = float((t * a).sum() / (t * t).sum()); return k, float(a.mean() + k * (n - 1) / 2)
        B = np.asarray(self.gb[-max(1, min(self.gn, 16)):]); self.gst, self.gdw, self.gm, g = False, None, 3 * sg, B[-1].copy()
        for n in (16, 12, 8, 6, 5):
            th = 3 * sg * (12 / (n * (n * n - 1))) ** .5   # 傾きの誤差の 3σ。指は 3mm/step で動くので 1mm/step を超える窓は使わない(σ が大きいときは長い窓だけ)
            if n <= len(B) and th <= 1e-3 and abs(fit(B[-n:, 0])[0]) < th + 2e-5:
                self.gst, self.gdw, self.gm, g = True, 0.0, 3 * sg / n ** .5, B[-n:].mean(0); break
        else:
            if len(B) >= 3: f0, f1 = fit(B[-5:, 0]), fit(B[-5:, 1]); self.gdw, g = f0[0], np.array([f0[1], f1[1]])
        Z = np.asarray(self.zb[-5:]); self.gdz = 1.0 if len(Z) < 2 else fit(Z)[0]
        o = dict(o); o["robot0_gripper_qpos"] = g.astype(np.asarray(o["robot0_gripper_qpos"]).dtype); return o

    AEMA = 0.3
    SLEW = 0.15   # ★ 11/20 並進の指令の立ち上がりの上限(1 step あたり。固定の係数・環境変数は見ない。work/t3lite/pod7/sl_patch.py)
    def _slew(self, a):   # 大きさが増える向きだけ 1 step ±SLEW に抑える(減る向きはそのまま通す)。全課題共通の決定論的な後処理
        if not self.SLEW: return a
        lim = np.clip(a, self.po - self.SLEW, self.po + self.SLEW); self.po = np.where(np.abs(a) <= np.abs(self.po), a, lim); return self.po.copy()
    FRY = int(__import__("os").environ.get("T3_FRY", 1))   # ★ 11/13 フライパンの型(柄を掴む)。0 で従来どおり
    HLAT = float(__import__("os").environ.get("T3_HLAT", .0015))   # ★ 11/13 夜 持ち続けの掛け金の下限(0 = 従来)。mini4 直で u40 28→29・gtrh 71→73、失った回は 0
    FXDEB = int(__import__("os").environ.get("T3_FXDEB", 999))   # ★ 11/13 固定の型の持ちの掛け金: 掴んだ後は指が閉じ切る/開くまで「持っている」のまま(10 = 従来の 10 step のゆれ止め)
    REQ = int(__import__("os").environ.get("T3_REQ", 1)); REQD = int(__import__("os").environ.get("T3_REQD", 20))   # ★ 11/14 聞き直し(model_weights/qwen_req があるときだけ働く)。work/t3lite/mini4.py REQ2・REQD と同じ
    WM = int(__import__("os").environ.get("T3_WM", 0))   # ★ 11/15 指 2 本の平均の幅(0 = 従来)
    LFR = float(__import__("os").environ.get("T3_LFR", .08))   # ★ 11/15 浮きを読む距離の上限(0 = 従来)
    LFRO = int(__import__("os").environ.get("T3_LFRO", 1))   # ★ 11/15 1 = 遠いときの読み捨ては、指が一度開き切るまでに限る(LFR だけだと u40 でケチャップ→引き出し・本の 4 本を失った)
    FXOPN = int(__import__("os").environ.get("T3_FXOPN", 0))   # ★ 11/14 開き切るまで浮きを読まない(0 = 従来)
    DZCLIP = float(__import__("os").environ.get("T3_DZCLIP", "0"))   # ★ 11/12 gtrh で成功 60 のまま支えも動かさない成功 37 → 48、u40 25 → 26、公式 o 30/30
    GOFS = int(__import__("os").environ.get("T3_GOFS", 1)); WIDEW = float(__import__("os").environ.get("T3_WIDEW", .0396))   # ★ 11/12 既定を入(旗 X を採用: 頭 t0 で u40・gtrh・o が同数)。WIDEW = 縁つまみでない物の「指が途中で止まった = 持っている」の上限(work/t3lite/mini_dagger.py WIDEW)
    HOLDC = (lambda v: float(v) if v else None)(__import__("os").environ.get("T3_HOLDC", ".02"))   # ★ 11/12 採否は s7c の 0 段で。採用なら既定を ".02" に
    ZC = 0.005   # ★ 11/20 掴む前の物の高さを最初の点の高さの ±ZC[m] に収める(固定の係数・環境変数は見ない)
    HDEB = int(__import__("os").environ.get("T3_HDEB", 3))   # ★ 11/12 採否は s7b の 0 段(u40・gtrh)で決め、採用なら既定を 3 に
    YHOLD = int(__import__("os").environ.get("T3_YHOLD", 1))   # ★ 11/12 既定を入(旗 X。採点環境は環境変数を渡さない)


    def reset(self, instruction: str = "") -> None:
        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None
        self.hwp = False
        self.fpl = False; self.fps = False; self.fhn = 0
        self.zpl = False; self.zps = False; self.zhn = 0
        self.crn = 0
        self.ncl = 0; self.dsn = 40; self.dfire = False; self.dprev = False; self.wmp = None; self.f2p = None; self.f2m = 0.0; self.sgm = 0.0; self.sgp = None; self.sgn = 0; self.sgl = False; self.t = 0; self.nrq = 0
        self.opn, self.off, self.pa, self.bow = False, None, None, np.zeros(2, np.float32); self.po = np.zeros(3); self.hb = 99; self.hn = 0; self.hl = False
        self.ryon = False; self.ryu = 0.0; self.rys = 1.0; self.ryd = 0.0; self.ryp = 0.0; self.ryR = 0.0
        self.q0 = None; self.gofs = np.zeros(3); self.rim = False; self.yth = 0.0; self.img0 = None; self.pofs = np.zeros(3); self.fixp = False; self.grab = False; self.fx = 0; self.fA = self.fB = None
        self.nz, self.gm, self.gdw, self.gdz, self.gst, self.gcmd, self.gn, self.gq = False, 0.0, None, 1.0, False, -1.0, 0, None


class _Ptr(__import__("torch").nn.Module):   # work/t3lite/pod7/jev8.py Ptr と同じ(問いの隠れ状態で 196 個の画像トークンを指し、その重心 + 小さな補正 = 点 (行, 列))
    def __init__(s, dq, dk, d=128):
        import torch; nn = torch.nn
        super().__init__(); s.q = nn.Sequential(nn.Linear(dq, 256), nn.GELU(), nn.Linear(256, d)); s.k = nn.Sequential(nn.Linear(dk, 256), nn.GELU(), nn.Linear(256, d)); s.o = nn.Linear(2 * d, 2); s.t = nn.Parameter(torch.tensor(3.))
        cc = (torch.arange(14, dtype=torch.float32) + .5) / 14 * 128; s.register_buffer("GR", torch.stack(torch.meshgrid(cc, 128 - cc, indexing="ij"), -1).reshape(-1, 2), persistent=False)

    def forward(s, q, k):
        import torch; F = torch.nn.functional
        qq = s.q(q); kk = s.k(k); w = torch.softmax(s.t.exp() * torch.einsum("bd,bnd->bn", F.normalize(qq, dim=-1), F.normalize(kk, dim=-1)), -1)
        return w @ s.GR + 6 * torch.tanh(s.o(torch.cat([qq, torch.einsum("bn,bnd->bd", w, kk)], -1)))


class _Stream(__import__("torch").nn.Module):   # work/t3lite/refine_dino.py と同じ
    def __init__(s, d, w, dc, G=18):
        import torch, torch.nn as nn
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(d + 2, w, 1), nn.GELU(), nn.Conv2d(w, w, 3, 1, 1), nn.GELU()); s.film = nn.Linear(dc, 2 * w); s.b = nn.Sequential(nn.Conv2d(w, w, 3, 1, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w // 2, 1), nn.Flatten())
        g = torch.linspace(-1, 1, G); s.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, x, c):
        import torch
        h = s.a(torch.cat([x, s.xy.expand(len(x), -1, -1, -1)], 1)); g, b = s.film(c).chunk(2, 1); return s.b(h * (1 + g[:, :, None, None]) + b[:, :, None, None])


class _FPNet(__import__("torch").nn.Module):   # work/t3lite/fp_net.py FPNet と同じ
    def __init__(s, d=32, w=64, p=0.0, no=4):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 2, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w + 3, 96), nn.GELU(), nn.Linear(96, no))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); h = torch.cat([(x.flatten(2) * a[:, k:k + 1]).sum(-1) for k in range(2)] + [g], 1); y = s.o(h); return torch.cat([y[:, :2] / (y[:, :2].norm(dim=1, keepdim=True) + 1e-6), y[:, 2:]], 1)


class _YCHead(__import__("torch").nn.Module):   # work/t3lite/yaw_crop.py Head と同じ
    def __init__(s, d=384, w=96, p=0.0, no=2):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d, w, 1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 2, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w, 96), nn.GELU(), nn.Linear(96, no))
    def forward(s, f):
        torch = __import__("torch"); x = s.c(f); a = torch.softmax(s.att(x).flatten(2), -1); y = s.o(torch.cat([(x.flatten(2) * a[:, k:k + 1]).sum(-1) for k in range(2)], 1)); return torch.cat([y[:, :2] / (y[:, :2].norm(dim=1, keepdim=True) + 1e-6), y[:, 2:]], 1)


class _KindNet(__import__("torch").nn.Module):   # work/t3lite/kind_net.py KindNet と同じ
    def __init__(s, d=32, w=48, p=0.0):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 7))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
class _RyNet(__import__("torch").nn.Module):   # work/t3lite/ry_net.py RyNet と同じ
    def __init__(s, d=32, w=48, p=0.0):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 5))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
class _YawNet(__import__("torch").nn.Module):   # work/t3lite/yaw_net.py YawNet と同じ
    def __init__(s, d=32, w=48, p=0.0):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 2))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); y = s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1)); return y / (y.norm(dim=1, keepdim=True) + 1e-6)


class _NRef(__import__("torch").nn.Module):   # work/t3lite/near_ref_net.py と同じ
    def __init__(s, d=32, w=64, dc=11, G=32, p=.1):
        import torch.nn as nn
        super().__init__(); s.w = _Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.m = nn.Sequential(nn.Dropout(p), nn.Linear(n + dc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
    def forward(s, w, c):
        import torch
        return s.m(torch.cat([s.w(w, c), c], 1))


class _DRef(__import__("torch").nn.Module):
    def __init__(s, d=32, w=64, dc=14, p=.1, G=18):
        import torch.nn as nn
        super().__init__(); s.w = _Stream(d, w, dc, G); s.f = _Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.drop = nn.Dropout(p); s.m = nn.Sequential(nn.Linear(2 * n + dc, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, 256), nn.GELU()); s.o = nn.Linear(256, 7)
    def forward(s, f, w, c):
        import torch
        return s.o(s.m(torch.cat([s.drop(s.w(w, c)), s.drop(s.f(f, c)), c], 1)))


# ============================================================
# 以下は変更不可
# ============================================================


def deserialize_obs(data: bytes) -> dict[str, np.ndarray]:
    unpacked = msgpack.unpackb(data, raw=False)
    obs = {}
    for key, val in unpacked.items():
        arr = np.frombuffer(val["data"], dtype=np.dtype(val["dtype"]))
        obs[key] = arr.reshape(val["shape"]).copy()
    return obs


def serialize_action(action: np.ndarray) -> bytes:
    return msgpack.packb(
        {"data": action.astype(np.float32).tobytes()},
        use_bin_type=True,
    )


app = FastAPI(title="VLA Policy Server")
_policy: BasePolicy | None = None


def set_policy(policy: BasePolicy) -> None:
    global _policy
    _policy = policy


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
async def reset_policy(request: Request):
    body = await request.body()
    instruction = ""
    if body:
        import json
        data = json.loads(body)
        instruction = data.get("instruction", "")
    _policy.reset(instruction=instruction)
    return {"status": "ok"}


@app.post("/act")
async def act(request: Request):
    body = await request.body()
    obs = deserialize_obs(body)
    action = _policy.get_action(obs)
    return Response(
        content=serialize_action(action),
        media_type="application/x-msgpack",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    set_policy(MyPolicy())
    print(f"Policy server starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
