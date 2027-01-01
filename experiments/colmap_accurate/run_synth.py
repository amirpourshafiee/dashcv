from lab import *; import scene3d
for seed in (1,2):
    im=F/f'synth{seed}'
    if not (im/'photo_000.png').exists():
        im.mkdir(exist_ok=True); ref=scene3d.build(im,n=14,step=.6,seed=seed,roll=[3.1*(i%2) for i in range(14)]); pickle.dump({i.name:np.array(i.projection_center()) for i in ref.images.values()},open(im/'pos.pkl','wb'))
    pos=pickle.load(open(im/'pos.pkl','rb')); n=sorted(pos); pairs=[(n[i],n[j]) for i in range(14) for j in range(i+1,min(14,i+6))]
    data=dict(g=match(f'synth{seed}',im,pairs,'g',grow=1),vg=match(f'synth{seed}',im,pairs,'vg',views=1,grow=1))
    print('SCENE',seed,'(units: metres-like, camera path about 8 long)')
    for v in VAR: show(one(f'synth{seed}',im,data,v,pos,'SIMPLE_PINHOLE'))
