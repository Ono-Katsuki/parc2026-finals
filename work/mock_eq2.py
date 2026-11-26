# 提出版サーバと A/B サーバ(te_srv)の行動列が、既定の設定でビット一致するかを模擬の推論で確かめる(/tmp から移設 10/17)
import importlib.util, os, numpy as np
def load(p, n):
    sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m.MyPolicy
T = load("work/te_srv/policy_server.py", "te")
def mk(C):
    o = C.__new__(C); o.instruction = "x"; o.torch = type("t", (), {"manual_seed": staticmethod(lambda s: None)})
    rng = np.random.default_rng(0); o.n = 0
    def inf(obs):
        o.n += 1; r = np.cumsum(rng.normal(0, 0.1, (8, 7)), 0).astype(np.float32); r[:, 6] = np.sign(r[:, 6] + 1e-6); return r
    o._infer = inf; return o
def roll(o, budget=None, env=None, n=120):
    if env: os.environ.update(env)
    if budget is not None: o.TE_BUDGET_SEC = budget
    o.reset("x"); o._t_first = None
    out = np.stack([o.get_action({}) for _ in range(n)])
    for k in (env or {}): del os.environ[k]
    return out, o.n
for name, path, env, budget in [("gvss", "finals_gvss/policy_server.py", {"PARC_GROOVE": "1", "PARC_GV_MU": "0.03", "PARC_GV_EPS": "0.5"}, None),
                                ("gv", "finals_gv/policy_server.py", {"PARC_GROOVE": "1"}, None),
                                ("te", "finals_te/policy_server.py", {"PARC_TE_K": "1", "PARC_TE_M": "0.01", "PARC_ROT_EMA": "0.5"}, 3600),
                                ("素(R1)", "work/f5rep27000_srv/policy_server.py", {}, None)]:
    a, na = roll(mk(load(path, name)), budget=budget); b, nb = roll(mk(T), env=env)
    print(name, "一致", np.array_equal(a, b), na, nb)
a, na = roll(mk(load("finals_gvp1/policy_server.py", "gvp1"))); b, nb = roll(mk(T), env={"PARC_GROOVE": "1", "PARC_GV_MU": "0.03", "PARC_GV_EPS": "0.5", "PARC_GV_ENDPIN": "100"})
print("gvp1 一致", np.array_equal(a, b), na, nb)
a2, _ = roll(mk(load("finals_gvss/policy_server.py", "gvss2")))
print("gvp1 と gvss は違う(念のため)", not np.array_equal(a, a2))
