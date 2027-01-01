from lab import *
folder=F/'odm_data_helenenschacht/images'; pos=gps(folder); pairs=near_pairs(pos,10)[300:340]; n=sorted({x for p in pairs for x in p})
t=time.time(); ph={k:core.read_gray(folder/k,1600)[0] for k in n}; rd=(time.time()-t)/len(n)
m=dashcv.Matcher(); m.extract(ph[n[0]]); t=time.time(); f={k:m.extract(v) for k,v in ph.items()}; ex=(time.time()-t)/len(n)
t=time.time(); full=[m.match(ph[a],ph[b]) for a,b in pairs]; mi=(time.time()-t)/len(pairs)
t=time.time(); [m.match_features(f[a],f[b]) for a,b in pairs]; mf=(time.time()-t)/len(pairs)
print(f'read {rd:.3f} s/photo, extract {ex:.3f} s/photo, match photos {mi:.3f} s/pair, match stored features {mf:.3f} s/pair')
# could each photo be described once, at its own heading? the rotation between two photos is then the difference of their headings
import collections; h={pairs[0][0]:0.}; todo=True
while todo:
    todo=False
    for (a,b),r in zip(pairs,full):
        d=r[3]['rotation']
        if r[3]['support']<.3: continue
        if a in h and b not in h: h[b]=h[a]+d; todo=True
        elif b in h and a not in h: h[a]=h[b]-d; todo=True
g={k:m.extract(ph[k],h[k]) for k in h}; A=B=0; dev=[]
for (a,b),r in zip(pairs,full):
    if a in g and b in g: k,_=m.match_features(g[a],g[b]); A+=len(r[2]); B+=len(k); dev.append(abs(np.degrees(np.remainder(h[b]-h[a]-r[3]['rotation']+np.pi,2*np.pi)-np.pi)))
print('headings for',len(h),'of',len(n),'| matches now',A,'described once',B,'| rotation disagreement median, 95%:',np.round(np.percentile(dev,[50,95]),2))
