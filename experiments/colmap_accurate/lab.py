"""Experiment harness: match once, combine in several ways, map, compare camera positions."""
import sys, os, pathlib, time, pickle, json, itertools, shutil
sys.path[:0]=[f'{pathlib.Path(__file__).resolve().parents[2]}/{d}' for d in ('python','plugins/colmap','tuning','tests')]
import numpy as np, pycolmap, dashcv
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import combine
from dash_colmap import core
pycolmap.logging.minloglevel=2
F=pathlib.Path(os.environ.get('FLIGHTS','flights')).resolve(); C=F/'cache'; C.mkdir(exist_ok=True,parents=True)
def gps(folder):
    from PIL import Image
    out={}
    for p in sorted(pathlib.Path(folder).iterdir()):
        if p.suffix.lower() not in('.jpg','.jpeg','.png'): continue
        g=Image.open(p).getexif().get_ifd(0x8825)
        if 2 not in g: continue
        d=lambda v: float(v[0])+float(v[1])/60+float(v[2])/3600
        out[p.name]=(d(g[2])*(-1 if g[1]=='S' else 1),d(g[4])*(-1 if g[3]=='W' else 1),float(g[6]))
    la0,lo0,_=np.mean(list(out.values()),0); a=6378137.;f=1/298.257223563;e2=f*(2-f)
    def ecef(la,lo,h):
        la,lo=np.radians(la),np.radians(lo); N=a/np.sqrt(1-e2*np.sin(la)**2); return np.array([(N+h)*np.cos(la)*np.cos(lo),(N+h)*np.cos(la)*np.sin(lo),(N*(1-e2)+h)*np.sin(la)])
    o=ecef(la0,lo0,0); s,c=np.sin(np.radians([la0,lo0])),np.cos(np.radians([la0,lo0]))
    R=np.array([[-s[1],c[1],0],[-s[0]*c[1],-s[0]*s[1],c[0]],[c[0]*c[1],c[0]*s[1],s[0]]])
    return {k:R@(ecef(*v)-o) for k,v in out.items()}
def near_pairs(pos,k):
    n=sorted(pos); X=np.array([pos[i] for i in n]); D=np.linalg.norm(X[:,None]-X[None],axis=2); s=set()
    for i in range(len(n)):
        for j in np.argsort(D[i])[1:k+1]: s.add((n[min(i,j)],n[max(i,j)]))
    return sorted(s)
def match(name,images,pairs,mode,size=1600,**cfg):
    f=C/f'{name}-{mode}.pkl'
    if f.exists(): return pickle.load(open(f,'rb'))
    m=dashcv.Matcher(**cfg); ph=core._Photos(images,size,keep=40); K,S,M={}, {}, {}; t=time.time()
    for a,b in pairs:
        (x,sx),(y,sy)=ph[a],ph[b]; fa,fb,n,i=m.match(x,y)
        for q,fe,s in((a,fa,sx),(b,fb,sy)):
            if q not in K: K[q]=(fe.xy.astype(np.float32),fe.keypoints['scale'].copy()); S[q]=s
            else: assert len(K[q][0])==len(fe)
        M[a,b]=(n.astype(np.int32),i['points'][0],i['points'][1],i['origin'].astype(np.int8),i['ratios'])
    r=dict(K=K,S=S,M=M,seconds=time.time()-t); pickle.dump(r,open(f,'wb'),4); print(name,mode,len(pairs),'pairs',round(r['seconds']),'s',flush=True); return r
def write(db,ids,K,S,M,verify,min_matches=15):
    d=pycolmap.Database.open(db); d.clear_two_view_geometries(); d.clear_matches(); d.clear_keypoints(); kept=[]
    for p,k in K.items(): d.write_keypoints(ids[p],core.to_colmap(np.asarray(k),S[p]))
    for (a,b),v in M.items():
        if len(v[0])>=min_matches: d.write_matches(ids[a],ids[b],np.stack([v[0],v[1]],1).astype(np.uint32)); kept.append((a,b))
    d.close(); pf=str(db)+'.txt'; open(pf,'w').writelines(f'{a} {b}\n' for a,b in kept)
    o=pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed=0; o.ransac.max_error=verify; pycolmap.verify_matches(db,pf,o)
def inliers(db,ids,M):
    d=pycolmap.Database.open(db); out={}
    for (a,b),v in M.items():
        if not d.exists_two_view_geometry(ids[a],ids[b]): continue
        g=np.asarray(d.read_two_view_geometry(ids[a],ids[b]).inlier_matches)
        if len(g)==0: continue
        key=v[0].astype(np.int64)*(1<<32)+v[1]; keep=np.isin(key,g[:,0].astype(np.int64)*(1<<32)+g[:,1]); out[a,b]=[x[keep] for x in v]
    d.close(); return out
def align(P,Q):
    p,q=P-P.mean(0),Q-Q.mean(0); U,s,V=np.linalg.svd(q.T@p); D=np.diag([1,1,np.sign(np.linalg.det(U@V))]); R=U@D@V; c=np.trace(np.diag(s)@D)/(p**2).sum(); return c,R,Q.mean(0)-c*R@P.mean(0)
VAR={'plain':dict(),'adjust':dict(adj=1),'grown':dict(use=(0,2)),'grown+adjust':dict(use=(0,2),adj=1),'views':dict(src='vg',use=(0,1)),'views+adjust':dict(src='vg',use=(0,1),adj=1),'all+adjust':dict(src='vg',use=(0,1,2),adj=1)}
def one(name,images,data,var,pos,camera,seed=0,tag=''):
    o=VAR[var]; t0=time.time(); d=data[o.get('src','g')]; use=o.get('use',(0,)); K={p:k[0].astype(float) for p,k in d['K'].items()}
    M={q:tuple(x[np.isin(v[3],use)] for x in v[:3]) for q,v in d['M'].items()}
    K2,J=combine.join(K,list(M),M)
    w=F/'work'; w.mkdir(exist_ok=True); tag=tag or f'{name}-{var}-{seed}'; db=w/f'{tag}.db'; db.unlink(missing_ok=True); out=w/tag; shutil.rmtree(out,ignore_errors=True); out.mkdir()
    pycolmap.Database.open(db).close(); r=pycolmap.ImageReaderOptions(); r.camera_model=camera; pycolmap.import_images(db,images,pycolmap.CameraMode.SINGLE,image_names=sorted(K),options=r)
    x=pycolmap.Database.open(db); ids={i.name:i.image_id for i in x.read_all_images()}; x.close()
    write(db,ids,K2,d['S'],J,4.0); st={}
    if o.get('adj'):
        In=inliers(db,ids,J); K3,st=combine.adjust(K2,In); write(db,ids,K3,d['S'],In,o.get('again',4.0))
    t1=time.time(); po=pycolmap.IncrementalPipelineOptions(); po.random_seed=seed; po.multiple_models=False
    for k in ('ba_refine_principal_point',): setattr(po,k,False)
    m=pycolmap.incremental_mapping(db,images,out,po)
    if not m: return dict(var=var,seed=seed,photos=0)
    m=max(m.values(),key=lambda r:r.num_reg_images()); n=[i for i in m.images.values() if i.name in pos and i.has_pose]
    P=np.array([i.projection_center() for i in n]); Q=np.array([pos[i.name] for i in n]); c,R,t=align(P,Q); e=(c*P@R.T+t)-Q
    return dict(var=var,seed=seed,photos=m.num_reg_images(),of=len(K),points=m.num_points3D(),track=round(m.compute_mean_track_length(),2),px=round(m.compute_mean_reprojection_error(),3),rms=float(np.sqrt((e**2).sum(1).mean())),flat=float(np.sqrt((e[:,:2]**2).sum(1).mean())),up=float(np.sqrt((e[:,2]**2).mean())),join_s=round(t1-t0),map_s=round(time.time()-t1),adj=st,err={i.name:e[k].tolist() for k,i in enumerate(n)})
def show(r): print(f"{r['var']:14s} seed {r['seed']} photos {r['photos']}/{r.get('of')} points {r.get('points')} track {r.get('track')} reproj {r.get('px')} px  position error {r.get('rms',9):.4f} (flat {r.get('flat',9):.4f} up {r.get('up',9):.4f})  prep {r.get('join_s')} s map {r.get('map_s')} s {({k:round(v,3) for k,v in r['adj'].items()}) if r.get('adj') else ''}",flush=True)
