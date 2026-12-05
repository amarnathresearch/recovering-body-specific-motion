import numpy as np, json, itertools
z=np.load('/home/claude/dt4d_in/input/dt4d2d.npz')
m=json.load(open('/home/claude/dt4d_in/input/dt4d2d_meta.json'))['meta']
X=z['normal'][:, 0]          # full-length window, fixed camera
def feats(c):
    g=c.astype(np.float32).mean(-1); bg=np.median(g[:,0,:]); s=np.abs(g-bg); s=s/(s.max()+1e-6)
    H,W=s.shape[1:]; yy,xx=np.mgrid[:H,:W]
    a=s.sum((1,2))+1e-6; cx=(s*xx).sum((1,2))/a; cy=(s*yy).sum((1,2))/a
    sx=np.sqrt((s*(xx-cx[:,None,None])**2).sum((1,2))/a); sy=np.sqrt((s*(yy-cy[:,None,None])**2).sum((1,2))/a)
    f=np.stack([a/a[0],cx,cy,sx,sy],1); f=f-f[0]; return f
rows=[(i,r['object'],r['cls']) for i,r in enumerate(m) if r['role']=='test_animal' and r['cls']]
F={i:feats(X[i]) for i,_,_ in rows}
by={}
for i,o,c in rows: by.setdefault(o,{})[c]=i
objs=sorted(by); S={}
for a,b in itertools.combinations(objs,2):
    cs=set(by[a])&set(by[b]); v=[]
    for c in cs:
        fa,fb=F[by[a][c]].ravel(),F[by[b][c]].ravel()
        if fa.std()>0 and fb.std()>0: v.append(np.corrcoef(fa,fb)[0,1])
    if v: S[(a,b)]=(np.mean(v),len(v))
vals=np.array([s for s,_ in S.values()])
print('median',np.median(vals).round(2),'p99',np.quantile(vals,.99).round(2))
for k,(s,n) in sorted(S.items(),key=lambda kv:-kv[1][0])[:16]: print(k,round(s,3),n)
