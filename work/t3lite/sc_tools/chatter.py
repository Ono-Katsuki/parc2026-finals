import glob,numpy as np,os,json
R=[]
for f in sorted(glob.glob('work/t2eval/res_r3t2m4c41000/*.npz')):
    z=np.load(f,allow_pickle=True); m=json.loads(str(z['meta']))
    a=z['action_0']; g=(a[:,-1]>0).astype(int); fl=int(np.abs(np.diff(g)).sum()); ok=m.get('successes',m.get('success',m.get('n_success')))
    if isinstance(ok,list): ok=ok[0]
    R.append((m['task_id'][:64],len(a),fl,bool(ok)))
m0=json.loads(str(np.load(sorted(glob.glob('work/t2eval/res_r3t2m4c41000/*.npz'))[0],allow_pickle=True)['meta'])); print({k:(v if not isinstance(v,(list,dict)) else '...') for k,v in m0.items()})
print('件数',len(R),'成功',sum(r[3] for r in R))
for s in (True,False):
    x=[r for r in R if r[3]==s]
    if x: print('成功' if s else '失敗',len(x),'切替 中央',np.median([r[2] for r in x]),'4回以上',sum(r[2]>=4 for r in x),'8回以上',sum(r[2]>=8 for r in x),'16回以上',sum(r[2]>=16 for r in x),'step 中央',np.median([r[1] for r in x]),'300 step',sum(r[1]>=300 for r in x))
for r in sorted([r for r in R if not r[3]],key=lambda r:-r[2])[:14]: print(r)
