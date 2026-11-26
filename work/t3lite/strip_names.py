"""★ 11/19 構成 r/s の policy_server.py から、もう使っていない名前の表を消す: FXT(什器の部位の名前 → 型)・_fxt/_FxNet(DINO の什器の網、r では qwen_fx の頭に置き換え)・_rvis(椀/皿/マグの名前 → 縁の寸法。11/18 から種類の網の答えで上書きされていて、網が呼べないときだけ残っていた)。usage: strip_names.py <policy_server.py>"""
import sys, re
p = sys.argv[1]; L = open(p).read().split("\n"); out = []; i = 0
def blk(i, ind):   # i 行目から、字下げが ind 以下の次の定義までを飛ばす
    j = i + 1
    while j < len(L) and (L[j].strip() == "" or len(L[j]) - len(L[j].lstrip()) > ind): j += 1
    while L[j - 1].strip() == "": j -= 1
    return j
n = 0
while i < len(L):
    s = L[i]
    if s.startswith("    def _fxt(") or s.startswith("class _FxNet("): i = blk(i, len(s) - len(s.lstrip())); n += 1; continue
    if s.startswith("    def _rvis(") and out[-1].strip() == "@staticmethod": out.pop(); i = blk(i, 4); n += 1; continue
    if s.startswith("    FXT = {"): i += 1; n += 1; continue
    if "rv = self._rvis(on); " in s:
        a = s.index("rv = self._rvis(on); "); s = s[:a] + "self.bow = np.zeros(2, np.float32); self.rim = False   # 縁の寸法は下の種類の網から(名前の表は消した)"; n += 1
    out.append(s); i += 1
t = "\n".join(out).replace("(名前の表 _rvis は使わない)", "(名前の表は使わない)"); assert n == 5, n
for w in ("FXT", "_fxt", "_FxNet", "_rvis", "fxnet"): assert w not in t, w
compile(t, p, "exec"); open(p, "w").write(t); print("ok", len(L), "→", len(out))
