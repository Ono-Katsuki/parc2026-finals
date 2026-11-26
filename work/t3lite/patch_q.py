import sys, re
p = sys.argv[1]; s = open(p).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
# 1) 説明
rep('''    1) Qwen3.5-0.8B(LoRA を焼き込み)が最初の正面の画面と指示文から、掴む物と置き場所を画面の点 + 高さで答える
    2) 部屋の種類を当てる小さな CNN が逆投影のカメラ行列を選ぶ(3 通り)
    3) DINOv2-small の上の補正器が毎 step、正面・手首の画面から物と置き場所の位置を詰める
    4) 頭(2 層の MLP)が補正器の出力・手先の状態・指示文の単語から次の手を出す"""''',
'''    1) Qwen3.5-0.8B(LoRA を焼き込み、掴む側と置く側の 2 本)が最初の正面の画面と指示文から、掴む物の名前・位置と置き場所を画面の点 + 高さで答える
    2) 部屋の種類を当てる小さな CNN が逆投影のカメラ行列を選ぶ(3 通り)
    3) DINOv2-small の上の補正器(遠 + 手首の近距離)が毎 step、正面・手首の画面から物と置き場所の位置を詰める
    4) 頭(2 層の MLP)が補正器の出力・手先の状態・物の種類ごとの縁の寸法(定数)から次の手を出す
    5) 並進の行動だけ指数平均(全課題共通の決定論的な後処理)"""''')
# 2) 読み込み
rep('''        self.cams = {k: np.array(v)''', '''        self.qwenp = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_place"), dtype=qdt).to(dev).eval()
        self.cams = {k: np.array(v)''')
rep('''        self.h_mu = torch.as_tensor(K["mu"], device=dev); self.h_sd = torch.as_tensor(K["sd"], device=dev); self.NB = int(K["d_in"]) - 35
''', '''        self.h_mu = torch.as_tensor(K["mu"], device=dev); self.h_sd = torch.as_tensor(K["sd"], device=dev); assert int(K["d_in"]) == 40
        N = torch.load(D / "near.pt", weights_only=False, map_location="cpu"); self.nG = int(N["G"]); self.nsc = float(N["sc"])
        self.near = _NRef(int(N["d"]), G=self.nG, p=0.0).to(dev).eval(); self.near.load_state_dict(N["net"])
        self.nP = torch.as_tensor(N["P"], device=dev); self.npmu = torch.as_tensor(N["pmu"], device=dev); self.nmu = torch.as_tensor(N["mu"], dtype=torch.float32, device=dev); self.nsd = torch.as_tensor(N["sd"], dtype=torch.float32, device=dev)
''')
rep('''print(f"T3 小さな方策: Qwen3.5-0.8B+LoRA({qdt}) / 部屋 CNN / DINOv2-small+補正器 / 頭 入力 {K['d_in']} 隠れ {h} / {dev}", flush=True)''',
    '''print(f"T3 小さな方策: Qwen3.5-0.8B+LoRA x2({qdt}) / 部屋 CNN / DINOv2-small+補正器(遠+近) / 頭 入力 {K['d_in']} 隠れ {h} / 並進の指数平均 {self.AEMA} / {dev}", flush=True)''')
# 3) Qwen: 掴む(名前つき)は 1 本目、置くは 2 本目
rep('''        def gen(t, n):
            x = self.proc(text=[t], images=[im], return_tensors="pt").to(self.dev)
            if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(self.qdt)
            with torch.no_grad(): o = self.qwen.generate(''', '''        def gen(t, n, mdl):
            x = self.proc(text=[t], images=[im], return_tensors="pt").to(self.dev)
            if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(self.qdt)
            with torch.no_grad(): o = mdl.generate(''')
rep('''        ans = gen(txt, 60)
        if re.search(r'"place"\\s*:\\s*null', ans):
            head = ans[:re.search(r'"place"\\s*:', ans).end()] + " ["; ans = head + gen(txt + head, 24)
''', '''        ans0 = gen(txt, 60, self.qwen); ans = gen(txt, 60, self.qwenp)   # 掴む物の名前・位置は 1 本目、置き場所は 2 本目(学習時の ground811 と同じ)
        if re.search(r'"place"\\s*:\\s*null', ans):
            head = ans[:re.search(r'"place"\\s*:', ans).end()] + " ["; ans = head + gen(txt + head, 24, self.qwenp)
        mo = re.search(r'"object"\\s*:\\s*"([^"]*)"', ans0); oname = mo.group(1) if mo else ""
''')
rep('''        def d3(key):
            m = re.search(rf'"{key}"\\s*:\\s*\\[\\s*(-?[\\d.]+)\\s*,\\s*(-?[\\d.]+)\\s*,\\s*(-?[\\d.]+)\\s*\\]', ans)''',
    '''        def d3(key, ans):
            m = re.search(rf'"{key}"\\s*:\\s*\\[\\s*(-?[\\d.]+)\\s*,\\s*(-?[\\d.]+)\\s*,\\s*(-?[\\d.]+)\\s*\\]', ans)''')
rep('''        return d3("pick"), d3("place")''', '''        return d3("pick", ans0), d3("place", ans), oname''')
# 4) 補正器: 遠は見当から ±4cm(持つ前)・置き場所は ±5mm・手首の近距離補正器を常に重ねる(work/t3lite/mini3.py Sense と同じ固定値)
rep('''        if self.s_res: y[:6] += cond[0, 8:14]
        return y[:3] / 10, y[3:6] / 10, float(y[6])''', '''            if self.s_res: y[:6] += cond[0, 8:14]
            if y[6] <= 0: y[:3] = cond[0, 8:11] + np.clip(y[:3] - cond[0, 8:11], -.4, .4)   # y は 10 倍の単位
            y[3:6] = cond[0, 11:14] + np.clip(y[3:6] - cond[0, 11:14], -.05, .05)
            G = self.nG; x = (torch.nn.functional.interpolate(im("robot0_eye_in_hand_image"), size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.npmu) @ self.nP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.nsc; pr = torch.as_tensor(y[None, :3], device=self.dev)
            y[:3] = (self.near(h, torch.cat([(torch.as_tensor(st, device=self.dev) - self.nmu) / self.nsd, pr], 1)) + pr)[0].float().cpu().numpy()
        return y[:3] / 10, y[3:6] / 10, float(y[6])''')
# 5) 頭の入力と出力(work/t3lite/mini4.py see / evaluate と同じ)
a = s.index("            try: pk, pl = self.job.result(timeout=8.0); self.job = None"); b = s.index("    def reset(self, instruction: str = \"\") -> None:", s.index("class MyPolicy("))
s = s[:a] + '''            try: pk, pl, on = self.job.result(timeout=8.0); self.job = None
            except FutureTimeout: return np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
            if pk is None: self.prior = np.r_[e, e]
            else: self.prior = np.r_[pk, pl if pl is not None else pk]
            rv = self._rvis(on); self.bow = np.array([rv[0] / 0.05, rv[1] / 0.1] if rv else [0.0, 0.0], np.float32)
        prior = self.prior; r0, r1, lf = self._sense(o, prior); w = float(o["robot0_gripper_qpos"][0]); oh = e + r0
        dwp = None if self.wp is None else w - self.wp; self.opn = self.opn or w > .036; wst = self.wp is not None and abs(w - self.wp) < 2e-4
        hf = False   # 指だけの持ち判定: 一度開き切ったあと指が途中で止まっている
        if self.opn and dwp is not None: hf = (abs(dwp) < 2e-4 and w > .002) if w < .03 else (w < .0388 and -1.5e-4 < dwp <= 2e-5)
        held = (lf > 0 or hf) and w > .002
        if not held: self.off = oh - e
        elif lf <= 0 and self.off is not None: oh = e + self.off
        if not held: oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -.1, .1)
        if self.ZL is None or (not held and w > .03): self.ZL = float(oh[2])
        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e
        dw = 0.0 if self.wp is None else w - self.wp; dz = 1.0 if self.zp is None else e[2] - self.zp; self.wp = w; self.zp = float(e[2])
        st = self._state8(o).copy(); st[:3] = 0
        x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e,
                            [self.ZL - e[2], np.tanh(lf), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], self.bow,
                            [float(self.opn), float(wst), float(held)]]).astype(np.float32)
        with torch.no_grad(): y = self.head((torch.as_tensor(x, device=self.dev) - self.h_mu) / self.h_sd).float().cpu().numpy()
        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)
        self.pa = y[:3].copy() if self.pa is None else self.AEMA * y[:3] + (1 - self.AEMA) * self.pa; y[:3] = self.pa   # 並進だけ指数平均(全課題共通)
        return y.astype(np.float32)

    AEMA = 0.3

    @staticmethod
    def _rvis(name):   # 縁の半径・上端の高さ(物の種類ごとの定数。学習時の work/t3lite/mini_dagger.py rvis_of と同じ)
        n = (name or "").lower().replace("_", " ")
        if "bowl" in n: return (0.040, 0.035) if "white" in n else (0.053, 0.052)
        if "plate" in n: return (0.053, 0.052)
        if "mug" in n: return (0.044, 0.139) if "red" in n else (0.049, 0.103) if "yellow" in n else (0.047, 0.110)
        return None

''' + s[b:]
a = s.index("    def reset(self, instruction: str = \"\") -> None:", s.index("class MyPolicy(")); b = s.index("class _Stream(")
s = s[:a] + '''    def reset(self, instruction: str = "") -> None:
        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None
        self.opn, self.off, self.pa, self.bow = False, None, None, np.zeros(2, np.float32)


''' + s[b:]
# 6) 近距離補正器の網
a = s.index("class _DRef(")
s = s[:a] + '''class _NRef(__import__("torch").nn.Module):   # work/t3lite/near_ref_net.py と同じ
    def __init__(s, d=32, w=64, dc=11, G=32, p=.1):
        import torch.nn as nn
        super().__init__(); s.w = _Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.m = nn.Sequential(nn.Dropout(p), nn.Linear(n + dc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
    def forward(s, w, c):
        import torch
        return s.m(torch.cat([s.w(w, c), c], 1))


''' + s[a:]
open(p, "w").write(s); compile(s, p, "exec"); print("OK", len(s.splitlines()))
