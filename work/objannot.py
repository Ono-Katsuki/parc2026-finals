"""★ 10/02 物の位置の注釈の共通部品(annotate_replay / l90_annot_replay)。動かせる物(観測の *_pos)に、固定物(コンロ・棚・電子レンジ等、
本体の位置)と行き先の領域(コンロの調理面・棚の段・籠の中など、サイトの位置。引き出しや扉と一緒に動く)を足す。
kinds: o = 動かせる物 / f = 固定物 / r = 領域。学習側は 避ける物 = o だけ、「〇〇はどこ？」= o と f、行き先は r も使う。"""
import numpy as np

_PLACE = ("main_table_", "floor_", "kitchen_table_", "living_room_table_", "study_table_", "table_")
_TABLES = ("main_table", "kitchen_table", "living_room_table", "study_table", "floor", "table")


def names_and_getter(env, obs):
    inner = env.env
    objs = sorted(k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos"))
    fixes = []
    for fx, o in getattr(inner, "fixtures_dict", {}).items():
        if fx in _TABLES or any(fx.startswith(t) for t in _TABLES):
            continue
        try:
            fixes.append((fx, env.sim.model.body_name2id(o.root_body)))
        except Exception:
            pass
    regs = []
    for i in range(env.sim.model.nsite):
        s = env.sim.model.site_id2name(i)
        if s and s.endswith("_region") and not s.startswith(_PLACE):
            regs.append((s, i))
    names = objs + [f for f, _ in fixes] + [r for r, _ in regs]
    kinds = ["o"] * len(objs) + ["f"] * len(fixes) + ["r"] * len(regs)

    def get(ob):
        P = [np.asarray(ob[n + "_pos"], np.float32) for n in objs]
        P += [np.asarray(env.sim.data.body_xpos[b], np.float32) for _, b in fixes]
        P += [np.asarray(env.sim.data.site_xpos[i], np.float32) for _, i in regs]
        return np.stack(P)
    return names, kinds, get


def goal_objs(goal, names):
    """goal の最初の述語のうち、第 1 引数が names にあるもの: 第 1 引数 = 対象、第 2 引数 = 行き先(領域・固定物・物)。"""
    def own(n):
        if n is None:
            return None
        if n in names:
            return n
        import re
        m = re.match(r"(.+?_\d+)_", n)
        return m.group(1) if m and m.group(1) in names else None
    for g in goal:
        if len(g) > 1 and own(g[1]):
            return own(g[1]), (own(g[2]) if len(g) > 2 else None)
    return None, None
