#!/usr/bin/env python3
"""★ 11/20 測定用: work/t3sub_s6d の reset に T3_DBG の印(RESET <t>)を足す。発火(REQ)をどの本かに対応づけるため。zip の台本は T3_DBG を含む行を抜くので提出の形は変わらない。"""
p = "work/t3sub_s6d/policy_server.py"; s = open(p).read()
a = "        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None\n"
b = "        if __import__('os').environ.get('T3_DBG'): open(__import__('os').environ['T3_DBG'], 'a').write(f'RESET t {getattr(self, \"t\", 0)}\\n')   # 測定専用(採点は env を渡さない)\n"
assert s.count(a) == 1 and "RESET t" not in s; open(p, "w").write(s.replace(a, b + a)); compile(open(p).read(), p, "exec"); print("ok")
