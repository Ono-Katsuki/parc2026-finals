# 測定専用の写しに T3_SHARE(同じ重みの Qwen を 1 つに共有・聞き直しなしのとき 4 本目を読まない)を足す。旗なしの動きは変えない
import sys
p = sys.argv[1]; s = open(p).read()
a = '        self.qwenp = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_place"), dtype=qdt).to(dev).eval()\n'
a2 = '        _sh = bool(__import__("os").environ.get("T3_SHARE")) and bool(__import__("os").environ.get("T3_NOFIRE"))   # 測定専用: GPU の節約(同じ重みは 1 つを共有・聞き直しなしなら 4 本目は読まずに 1 本目を置く)\n        self.qwenp = self.qwen if (_sh and (D / "qwen_place").resolve() == (D / "qwen").resolve()) else AutoModelForImageTextToText.from_pretrained(str(D / "qwen_place"), dtype=qdt).to(dev).eval()\n'
b = '        self.qwenr = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_req"), dtype=qdt).to(dev).eval() if (self.REQ and (D / "qwen_req").is_dir()) else None'
b2 = '        self.qwenr = (self.qwen if _sh else AutoModelForImageTextToText.from_pretrained(str(D / "qwen_req"), dtype=qdt).to(dev).eval()) if (self.REQ and (D / "qwen_req").is_dir()) else None'
c = '        if self.qwenr is not None: self._ask(np.zeros((128, 128, 3), np.uint8), "pick up the object and place it on the table", True)'
c2 = '        if self.qwenr is not None and not _sh: self._ask(np.zeros((128, 128, 3), np.uint8), "pick up the object and place it on the table", True)'
for x, y in ((a, a2), (b, b2), (c, c2)):
    assert s.count(x) == 1, x[:60]; s = s.replace(x, y)
open(p, "w").write(s); print("ok")
