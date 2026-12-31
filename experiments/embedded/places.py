"""Which video is a photo from? python places.py, with the photos of phone2 and of this folder in $HARD/f2 and $HARD/f3."""
import sys,json,os,time,numpy as np,cv2,importlib.util
import dashcv
P=[(f'{os.environ["HARD"]}/{d}/data/',p) for d,j in (('f2','phone2'),('f3','embedded')) for p in json.load(open(pathlib.Path(__file__).parents[1]/j/'results/pairs.json')) if p['set']=='phone']
g=lambda r,n:cv2.cvtColor(cv2.imread(r+n),cv2.COLOR_BGR2GRAY)
A=[g(r,p['a']) for r,p in P];B=[g(r,p['b']) for r,p in P];G=[(r,p['group']) for r,p in P];print(len(P),'photos,',len(set(G)),'videos')
m=dashcv.Matcher(threads=2,fast=1)
for name,look in(('upright',m.extract),('any rotation',m.extract_any_rotation)):
    for turn in(0,1):
        x=dashcv.Index();t=time.time();[x.add(look(a)) for a in A];q=[look(np.ascontiguousarray(np.rot90(b)) if turn else b) for b in B];t1=time.time()
        r=[x.find(f) for f in q];t2=time.time();print(name,'asked photo turned 90' if turn else '',' first right %.0f%%, in first five %.0f%%'%(100*np.mean([bool(f) and G[f[0][0]]==G[i] for i,f in enumerate(r)]),100*np.mean([any(G[k]==G[i] for k,_ in f) for i,f in enumerate(r)])),'extract %.1f ms ask %.2f ms'%(500*(t1-t)/len(A),1000*(t2-t1)/len(A)))
x=dashcv.Index();f=[m.extract(a) for a in A]
for n in(300,3600,18000):
    while len(x)<n: x.add(f[len(x)%len(f)])
    t=time.time();[x.find(v) for v in f[:40]];print(n,'photos: ask %.1f ms'%(25*(time.time()-t)))
print()
F=[m.extract_any_rotation(a) for a in A];Q=[m.extract_any_rotation(b) for b in B]
for most,vot in((250,250),(250,120),(250,60),(120,120),(500,500),(1000,250)):
    x=dashcv.Index();[x.add(f,most) for f in F];t=time.time();r=[x.find(q,5,vot) for q in Q];t=time.time()-t
    print(most,'kept',vot,'vote: first %.0f%%, five %.0f%%, %.2f ms'%(100*np.mean([bool(f) and G[f[0][0]]==G[i] for i,f in enumerate(r)]),100*np.mean([any(G[k]==G[i] for k,_ in f) for i,f in enumerate(r)]),1000*t/len(Q)))
