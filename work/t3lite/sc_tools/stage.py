import json,sys,collections
def stage(r):
    if r["done"] and not r["collided"]: return "成功"
    if r["done"]: return "置けたが衝突"
    if r["collided"]: return "衝突で終了"
    if r.get("obj_lift_max",0)>0.03: return "持ち上げたが置けず"
    if r.get("obj_moved",0)>0.02: return "動かしたが持てず"
    if r.get("ee_to_obj_min",9)<0.06: return "寄ったが掴めず"
    return "寄れず"
def load(n):
    d={}
    for k in (0,1):
        for r in json.load(open(f"work/t3lite/fxh/{n}_{k}.json")):
            if isinstance(r,dict) and "task" in r: d[(r["task"],r["ep"])]=r
    return d
a=load(sys.argv[1]); b=load(sys.argv[2])
c=collections.Counter(); rows=[]
for k in sorted(a):
    if k not in b: continue
    sa,sb=stage(a[k]),stage(b[k]); c[(sa,sb)]+=1
    if sa=="成功" and sb!="成功": rows.append((k[0][:70],k[1],sb,b[k]["steps"],round(b[k].get("ee_to_obj_min",9)*100,1),round(b[k].get("obj_lift_max",0)*100,1),b[k].get("cond","")[-40:]))
print("素の段 → 全重ねの段"); 
for (sa,sb),n in sorted(c.items(),key=lambda x:-x[1]): print(f"  {sa} → {sb}: {n}")
for r in rows: print("  ",*r)
