from lab import *
folder=F/'odm_data_helenenschacht'; pos=gps(folder/'images'); L=[l.split() for l in open(folder/'GCP/gcp_list.txt')][1:]
from PIL import Image
# the surveyed points in the same local frame as the cameras
def local(la,lo,h):
    out={}; 
    g={}
    for p in sorted((folder/'images').iterdir()):
        e=Image.open(p).getexif().get_ifd(0x8825)
        if 2 in e: d=lambda v: float(v[0])+float(v[1])/60+float(v[2])/3600; g[p.name]=(d(e[2]),d(e[4]),float(e[6]))
    la0,lo0,_=np.mean(list(g.values()),0); a=6378137.;f=1/298.257223563;e2=f*(2-f)
    def ecef(la,lo,h): la,lo=np.radians(la),np.radians(lo); N=a/np.sqrt(1-e2*np.sin(la)**2); return np.array([(N+h)*np.cos(la)*np.cos(lo),(N+h)*np.cos(la)*np.sin(lo),(N*(1-e2)+h)*np.sin(la)])
    s,c=np.sin(np.radians([la0,lo0])),np.cos(np.radians([la0,lo0])); R=np.array([[-s[1],c[1],0],[-s[0]*c[1],-s[0]*s[1],c[0]],[c[0]*c[1],c[0]*s[1],s[0]]])
    return R@(ecef(la,lo,h)-ecef(la0,lo0,0))
G={}
for l in L: G.setdefault(l[6],dict(w=(float(l[1]),float(l[0]),float(l[2])),o=[]))['o'].append((l[5],float(l[3]),float(l[4])))
for g in G.values(): g['p']=local(*g['w'])
for v in sys.argv[1:]:
  for s in (0,1,2):
    d=F/'work'/f'helen-{v}-{s}'; sub=[x for x in d.iterdir() if x.is_dir()] if d.exists() else []
    if not sub: continue
    m=max((pycolmap.Reconstruction(x) for x in sub),key=lambda r:r.num_reg_images()); im={i.name:i for i in m.images.values() if i.has_pose}; n=[k for k in im if k in pos]
    c,R,t=align(np.array([im[k].projection_center() for k in n]),np.array([pos[k] for k in n])); E=[]; X=[]
    for g in G.values():
        A=[]; b=[]
        for f,u,w in g['o']:
            if f not in im: continue
            i=im[f]; q=np.asarray(i.camera.cam_from_img(np.array([u,w]))).ravel(); T=i.cam_from_world(); Rm=np.asarray(T.rotation.matrix()); ray=Rm.T@np.array([q[0],q[1],1.]); ray/=np.linalg.norm(ray); Pm=np.eye(3)-np.outer(ray,ray); A.append(Pm); b.append(Pm@i.projection_center())
        x=np.linalg.solve(sum(A),sum(b)); X.append(c*R@x+t); E.append(X[-1]-g['p'])
    E=np.array(E); up=E[:,2].mean(); print(f"{v:13s} seed {s}: {len(E)} surveyed points, flat {np.sqrt((E[:,:2]**2).sum(1).mean()):.4f} m, height offset {up:+.3f}, height spread {E[:,2].std():.4f}")
