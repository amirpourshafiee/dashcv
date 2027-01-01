from lab import *
import re
folder=F/'odm_data_helenenschacht/images'; pos=gps(folder); n=sorted(pos)
T={int(l.split()[0]):float(l.split()[1]) for l in open(F/'odm_data_helenenschacht/RTK_Data/101FTASK_Timestamp.mrk')}
num=lambda s:int(re.findall(r'\d+',s)[0]); t=np.array([T[num(i)] for i in n]); X=np.array([pos[i] for i in n]); V=np.full_like(X,np.nan)
for i in range(len(n)):
    j=[k for k in (i-1,i+1) if 0<=k<len(n) and abs(t[k]-t[i])<4]
    if j: a,b=(min(j+[i]),max(j+[i])); V[i]=(X[b]-X[a])/(t[b]-t[a])
sp=np.linalg.norm(V[:,:2],axis=1); print('speed m/s median',np.nanmedian(sp))
for l in open(F/'test.jsonl'):
    r=json.loads(l); E=np.array([r['err'][i] for i in n]); u=V[:,:2]/sp[:,None]; ok=np.isfinite(sp)&(sp>1)
    al=(E[:,:2]*u).sum(1); ac=E[:,0]*-u[:,1]+E[:,1]*u[:,0]
    d=(al[ok]*sp[ok]).sum()/(sp[ok]**2).sum()   # delay in s
    # full refit: similarity + delay
    P=E+X; delay=0
    for _ in range(20):
        Q=X.copy(); Q[ok]+=delay*V[ok]; c,R,tt=align(P[ok],Q[ok]); W=c*P[ok]@R.T+tt; D=W-X[ok]; delay=(D*V[ok]).sum()/(V[ok]**2).sum()
    e=W-(X[ok]+delay*V[ok]); print(f"{r['var']:13s} seed {r['seed']} n {ok.sum()} as measured: along {np.sqrt((al[ok]**2).mean()):.4f} across {np.sqrt((ac[ok]**2).mean()):.4f} up {r['up']:.4f} | one delay {1000*delay:.1f} ms -> rms {np.sqrt((e**2).sum(1).mean()):.4f} flat {np.sqrt((e[:,:2]**2).sum(1).mean()):.4f} up {np.sqrt((e[:,2]**2).mean()):.4f}")
