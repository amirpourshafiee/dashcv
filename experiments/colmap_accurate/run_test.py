from lab import *
name,folder='helen',F/'odm_data_helenenschacht/images'; pos=gps(folder); pairs=near_pairs(pos,10); print(len(pos),'photos',len(pairs),'pairs',flush=True)
data=dict(g=match(name,folder,pairs,'g',grow=1))
def go(v,s):
    r=one(name,folder,data,v,pos,'OPENCV',seed=s); show(r); open(F/'test.jsonl','a').write(json.dumps(r)+'\n')
for s in (0,1,2):
    for v in ('plain','grown+adjust'): go(v,s)
print('MAIN DONE',flush=True)
for s in (0,1,2): go('adjust',s)
print('DONE',flush=True)
