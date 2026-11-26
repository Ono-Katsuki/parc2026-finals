import sys, subprocess, re, json, collections
S="work/t3lite/"
def rows(n):
    out=subprocess.run(["./venv/bin/python",S+"pt_split.py",n,"1"],capture_output=True,text=True).stdout
    D={}
    for l in out.splitlines():
        m=re.match(r"\s+(.{62}) ep(\d) (\d) (.*)",l)
        if not m: continue
        t=m.group(1).strip(); pi=re.search(r"pi 全 ([\d.]+)",m.group(4)); pl=re.search(r"pl 全 ([\d.]+)",m.group(4))
        D[(t,int(m.group(2)))]=(int(m.group(3)),float(pi.group(1)) if pi else None,float(pl.group(1)) if pl else None)
    return D
def res(n):
    R={}
    for k in (0,1):
        ra=json.load(open(f"{S}fxh/{n}_{k}.json")); ra=ra if isinstance(ra,list) else ra.get("rows",ra.get("episodes"))
        for r in ra: R[(r["task"][:62].strip(),r["ep"])]=r
    return R
for c in sys.argv[1:]:
    A=rows("qft23b_"+c); B=rows("qft23bj_"+c); RA=res("qft23b_"+c); RB=res("qft23bj_"+c)
    print("==",c)
    same=sum(1 for k in A if k in B and A[k][1]==B[k][1]); print(" 掴む点が 2 回で同じ:",same,"/",len(A))
    # 置く点が 6cm 超 → 6cm 以下に直った本の結末
    fx=[k for k in A if k in B and A[k][2] and A[k][2]>6 and B[k][2]<=6]
    print(" 置く点が 6cm 超から直った本",len(fx),"| 元の成功",sum(A[k][0] for k in fx),"→",sum(B[k][0] for k in fx))
    for k in fx:
        a=RA[k]; b=RB[k]; print(f"   {k[0][:55]:55s} ep{k[1]} 置く {A[k][2]:.1f}→{B[k][2]:.1f}cm 掴む {A[k][1]:.1f} | 元 {A[k][0]} lift {a.get('obj_lift_max',0):.2f} step {a['steps']} → 後 {B[k][0]} lift {b.get('obj_lift_max',0):.2f} step {b['steps']} 衝突 {int(a['collided'])}→{int(b['collided'])}")
    print(" 得失の本:")
    for k in A:
        if k in B and A[k][0]!=B[k][0]:
            a=RA[k]; b=RB[k]; f=lambda v: "なし" if v is None else f"{v:.1f}"
            print(f"   {'得' if B[k][0] else '失'} {k[0][:50]:50s} ep{k[1]} 置く {f(A[k][2])}→{f(B[k][2])}cm 掴む {f(A[k][1])}→{f(B[k][1])} | lift {a.get('obj_lift_max',0):.2f}→{b.get('obj_lift_max',0):.2f} step {a['steps']}→{b['steps']} done {int(a['done'])}→{int(b['done'])} 衝突 {int(a['collided'])}→{int(b['collided'])}")
