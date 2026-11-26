#!/usr/bin/env python3
"""★ 11/20 種類の頭(Qwen 版。work/t3lite/pod7/kh.py)をサーバへ入れる書き換え。usage: kh_patch.py <policy_server.py>(その場で書き換える。2 度目は何もしない)
   重み model_weights/kh.pt があるときだけ使う(環境変数は見ない)。無ければ今までの DINO の種類の網のまま。
   1 本目の Qwen が答えた後、その答えの `"pick": [` までを入力へ足して前向き 1 回 → 最後の位置の隠れ状態(層は重みに記録)→ 頭 → kd 7 個。
   什器を動かす型(3 本目の答えを使うとき)と聞き直しのときは今までの網のまま。物の名前の文字列では分岐しない(什器の頭 fxh と同じ作り)。"""
import sys
p = sys.argv[1]; s = open(p).read()
if "self.kh = None" in s: print("もう入っている", p); sys.exit(0)
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
# 1) 読み込み
rep('        self.fxa = None   # ★ 11/18 物の種類ごとの扱いを決める網\n',
    '        self.fxa = None   # ★ 11/18 物の種類ごとの扱いを決める網\n'
    '        self.kh = None; self.kdq = None   # ★ 11/20 種類の頭(Qwen 版): 1 本目の答えの "pick": [ の位置の隠れ状態 → 学習した頭 → 種類の値 7 個。全重ねの摂動で DINO の種類の網の値が変わる分を、指示文も読める Qwen の側で読む(work/t3lite/pod7/kh.py)\n'
    '        if (D / "kh.pt").is_file():\n'
    '            K2_ = torch.load(D / "kh.pt", weights_only=False, map_location="cpu"); n_ = torch.nn.Sequential(torch.nn.Linear(int(K2_["d"]), 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 7)); n_.load_state_dict(K2_["net"]); self.kh = (n_.to(dev).eval(), int(K2_["layer"]), K2_["mu"].to(dev), K2_["sd"].to(dev))\n')
# 2) _ask: 1 本目の答えの後に前向き 1 回
a = '        mo = re.search(r\'"object"\\s*:\\s*"([^"]*)"\', ans0); oname = mo.group(1) if mo else ""\n'
rep(a,
    '        self.kdq = None\n'
    '        if self.kh is not None and not req and self.fxa is None:\n'
    '            mp_ = re.search(r\'"pick"\\s*:\\s*\\[\', ans0)\n'
    '            if mp_:\n'
    '                x = self.proc(text=[txt], images=[im], return_tensors="pt").to(self.dev); n0 = x["input_ids"].shape[1]; x = dict(x)\n'
    '                ext = torch.tensor([self.proc.tokenizer(ans0[:mp_.end()], add_special_tokens=False)["input_ids"]], device=self.dev)\n'
    '                for k_ in list(x):   # 列の長さを持つ入力は全部、答えの頭のぶん伸ばす\n'
    '                    if torch.is_tensor(x[k_]) and x[k_].ndim == 2 and x[k_].shape[1] == n0: x[k_] = torch.cat([x[k_], ext if k_ == "input_ids" else torch.ones_like(ext) if k_ == "attention_mask" else torch.zeros_like(ext).to(x[k_].dtype)], 1)\n'
    '                x["pixel_values"] = x["pixel_values"].to(self.qdt)\n'
    '                with torch.no_grad(): y_ = self.kh[0](((self.qwen(**x, output_hidden_states=True).hidden_states[self.kh[1]][0, -1].float() - self.kh[2]) / self.kh[3])[None])[0].float().cpu().numpy().astype(np.float64)\n'
    '                self.kdq = np.r_[y_[0] * 0.1, y_[1:5], y_[5] * 0.05, y_[6] * 0.1]\n' + a)
# 3) 使う所
a = '            kd = self._kind(self.img0, pk) if (pk is not None and self.img0 is not None) else None'
i = s.index(a); assert s.count(a) == 1; j = s.index("\n", i) + 1
s = s[:j] + '            if kd is not None and getattr(self, "kdq", None) is not None: kd = self.kdq   # ★ 11/20 種類の頭(Qwen 版)があればその値\n' + s[j:]
# 4) 測定専用の記録があればそこへ kdq も
a = '"ansf": ansf, "room": r,'
if s.count(a) == 1: s = s.replace(a, '"ansf": ansf, "kdq": (self.kdq.tolist() if self.kdq is not None else None), "room": r,')
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)
