#!/usr/bin/env python3
"""★ 11/20 測定専用の写し(Pod の t3sub_s6q_ft23b_<名>/policy_server.py)から、測定専用の行を抜いて提出の形にする。
usage: sub_strip.py <測定用の policy_server.py> <出力の policy_server.py>
   抜くもの: T3_SHARE/T3_NOFIRE の共有の旗 _sh(重みは 1 本ずつ読む元の形へ)・T3_HEAD(頭は head.pt だけ)・T3_CAMNET(CAMNET は既定 True)・
            「if __import__('os').environ.get('T3_…'): …」の 1 行だけの測定用の文(T3_XLOG・T3_DBG・T3_NOFIRE・T3_KLOG・T3_CAMF・T3_NOFAR ほか)。
   残すもの: クラス属性の既定値の行(これまでの提出と同じ形。採点環境は環境変数を渡さないので既定値になる)。
   聞き直しを止めるのは環境変数でなく「model_weights/qwen_req を入れない」こと(qwenr が None → 終わりの出力は使われない)。
   抜いた後で、測定用の名前が 1 つも残っていないこと・compile できることを確かめる。同じかどうかは Pod の厳密な対で確かめる(sub_chk)。"""
import sys, re
src, dst = sys.argv[1], sys.argv[2]; s = open(src).read()
def rep(a, b, n=1):
    global s; assert s.count(a) == n, (a[:70], s.count(a)); s = s.replace(a, b)
L = s.split("\n"); i = [k for k, l in enumerate(L) if l.startswith("        _sh = bool(")]; assert len(i) == 1, i; del L[i[0]]; s = "\n".join(L)
rep('self.qwenp = self.qwen if (_sh and (D / "qwen_place").resolve() == (D / "qwen").resolve()) else AutoModelForImageTextToText', 'self.qwenp = AutoModelForImageTextToText')
rep('self.qwenr = (self.qwen if _sh else AutoModelForImageTextToText.from_pretrained(str(D / "qwen_req"), dtype=qdt).to(dev).eval()) if', 'self.qwenr = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_req"), dtype=qdt).to(dev).eval() if')
rep("if self.qwenr is not None and not _sh:", "if self.qwenr is not None:")
rep("""torch.load(__import__('os').environ.get("T3_HEAD") or D / "head.pt",""", 'torch.load(D / "head.pt",')
rep('if (self.CAMNET or __import__("os").environ.get("T3_CAMNET")) and', "if self.CAMNET and")
MEAS = r"T3_(XLOG|DBG|NOFIRE|KLOG|GLOG|SLOG|PLOG|GFIX|PFIX|CAMLOG|CAMF|NOFAR|KNAME|SHARE|HEAD|CAMNET)\b|PARC_"
code = lambda l: l.split("   # ")[0]   # 行末の注記(「   # 」より後ろ)は見ない
out, cut = [], []
for l in s.split("\n"):
    if re.search(MEAS, code(l)):
        assert re.match(r"""\s+if __import__\(['"]os['"]\)\.(environ\.get|path\.exists)\(""", l), "1 行だけの測定用の文でない: " + l[:120]
        cut.append(l); continue
    out.append(l)
s = "\n".join(out)
assert "_sh" not in re.sub(r"[A-Za-z0-9_]_sh|_sh[A-Za-z0-9_]", "", s), "_sh が残っている"
bad = [l[:120] for l in s.split("\n") if re.search(MEAS, code(l))]; assert not bad, bad
assert re.search(r"^    CAMNET = True", s, re.M), "CAMNET が既定 True でない"
compile(s, dst, "exec"); open(dst, "w").write(s)
print(f"抜いた行 {len(cut)}:"); [print("  -", re.search(MEAS, code(l)).group(0), "|", l.strip()[:90]) for l in cut]
print("残った environ の行:", len([l for l in s.split('\n') if 'environ' in l]), "(クラス属性の既定値と HF_HUB_OFFLINE)")
