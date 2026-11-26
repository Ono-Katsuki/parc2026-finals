"""2 つの通しの結果(.json)を回ごとに対にして、違う回だけ並べる。usage: pair_json.py <素の .json> <比べる .json>"""
import sys, json
def L(f):
    R = json.load(open(f)); return R if isinstance(R, list) else R.get("episodes", R.get("results", []))
A, B = L(sys.argv[1]), L(sys.argv[2]); assert len(A) == len(B), (len(A), len(B))
st = lambda r: "ok" if (r["done"] and not r["collided"]) else ("衝" if r["collided"] else "--")
same = 0; g = l = 0
for i, (a, b) in enumerate(zip(A, B)):
    assert a.get("task") == b.get("task"), (i, a.get("task"), b.get("task"))
    if st(a) == st(b) and int(a["steps"]) == int(b["steps"]): same += 1; continue
    g += st(a) != "ok" and st(b) == "ok"; l += st(a) == "ok" and st(b) != "ok"
    print(f"  {i:2d} {str(a.get('task'))[:60]:60s} {st(a)} s{int(a['steps'])} → {st(b)} s{int(b['steps'])}")
print(f"本数 {len(A)}・結果も step も同じ {same}・得 {g} 失 {l}・成功 {sum(st(a) == 'ok' for a in A)} → {sum(st(b) == 'ok' for b in B)}・done {sum(bool(a['done']) for a in A)} → {sum(bool(b['done']) for b in B)}・衝突 {sum(bool(a['collided']) for a in A)} → {sum(bool(b['collided']) for b in B)}")
