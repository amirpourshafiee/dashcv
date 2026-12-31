from lab import *
for name,folder,k in (('brighton',F/'drone_dataset_brighton_beach/images',10),('aukerman',F/'odm_data_aukerman/images',10)):
    pos=gps(folder); pairs=near_pairs(pos,k); print(name,len(pos),'photos',len(pairs),'pairs',flush=True)
    data=dict(g=match(name,folder,pairs,'g',grow=1),vg=match(name,folder,pairs,'vg',views=1,grow=1))
    n=[len(v[0]) for v in data['g']['M'].values()]; print('matches per pair median',np.median(n),'below 50:',sum(x<50 for x in n))
    for v in ('plain','adjust','grown','grown+adjust','views+adjust','all+adjust'): r=one(name,folder,data,v,pos,'OPENCV'); show(r); open(F/'dev.jsonl','a').write(json.dumps(dict(set=name,**r))+'\n')
print('DONE')
