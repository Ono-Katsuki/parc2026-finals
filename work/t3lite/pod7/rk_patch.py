"""★ 11/22 聞き直しの後(2 つ目の物)にも、掴み方の頭 kh と置く点の Jev の中央値を通す(Codex の指摘・backlog #1 の続き)。
今までは req のとき両方とも外れていた = 2 つ目は古い作りのまま。頭は 1 本目・2 本目の Qwen の隠れ状態で教えてあるので、聞き直しの答え(qwen_req)を頭に付けて同じ Qwen に通す。
usage: rk_patch.py <policy_server.py>   全課題に共通・重みは増えない。2 行を書き換え、どちらも 1 回ずつ当たらなければ止まる。"""
import sys
p = sys.argv[1]; s = open(p).read()
for a, b in [("if self.jev is not None and not req:", "if self.jev is not None:"),
             ("if self.kh is not None and not req and self.fxa is None:", "if self.kh is not None and (req or self.fxa is None):")]:
    assert s.count(a) == 1, a; s = s.replace(a, b)
open(p, "w").write(s); print("RK_PATCH_DONE", p)
