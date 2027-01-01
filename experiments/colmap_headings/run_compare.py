"""python run_compare.py new|old FLIGHT...   Set FLIGHTS to the folder with the flights, and for old OLD_PLUGIN to plugins/colmap as it was before this change.
NOMAP=1: matching only, for timing."""
import sys,os,time,json,pathlib,shutil
ROOT=pathlib.Path(__file__).resolve().parents[2]
old=sys.argv[1].startswith('old'); sys.path[:0]=([os.environ['OLD_PLUGIN']] if old else [str(ROOT/'plugins/colmap')])+[str(ROOT/'python'),str(ROOT/'experiments/colmap_accurate')]
import dash_colmap.core  # before lab, which puts the repository's own version first
from lab import *
assert (os.environ.get('OLD_PLUGIN','?') in core.__file__)==old, core.__file__
sets=dict(sheffield3=F/'drone_dataset_sheffield_park_3',caliterra=F/'odm_data_caliterra/images',brighton=F/'drone_dataset_brighton_beach/images',aukerman=F/'odm_data_aukerman/images',helen=F/'odm_data_helenenschacht/images')
for n in sys.argv[2:]:
    folder=sets[n]; pos=gps(folder); names=sorted(pos); tag=f'cmp-{n}-{sys.argv[1]}'; db=F/'work'/(tag+'.db'); db.unlink(missing_ok=True)
    if n=='sheffield3':  # photos sit beside other files
        d=F/'sheffield3'; d.mkdir(exist_ok=True); [os.path.exists(d/k) or os.link(folder/k,d/k) for k in names]; folder=d
    pairs=near_pairs(pos,10); t=time.time(); r=core.run(db,folder,pairs,rotation='any',camera_model='OPENCV',single_camera=True); s=time.time()-t
    print(n,sys.argv[1],f'{s:.0f} s',{k:v for k,v in r.items() if k!='keypoints'},flush=True)
    if os.environ.get("NOMAP"): continue
    for seed in ((0,) if n=="caliterra" else (0,1,2) if n=="helen" else (0,1)):
        out=F/'work'/f'{tag}-{seed}'; shutil.rmtree(out,ignore_errors=True); out.mkdir(); po=pycolmap.IncrementalPipelineOptions(); po.random_seed=seed; po.ba_refine_principal_point=False; ms=pycolmap.incremental_mapping(db,folder,out,po)
        m=max(ms.values(),key=lambda r:r.num_reg_images()); I=[i for i in m.images.values() if i.has_pose and i.name in pos]; P=np.array([i.projection_center() for i in I]); Q=np.array([pos[i.name] for i in I]); c,R,tt=align(P,Q); e=(c*P@R.T+tt)-Q
        q=dict(set=n,which=sys.argv[1],seed=seed,seconds=round(s),**r,placed=len(I),position=float(np.sqrt((e**2).sum(1).mean()))); print('   seed',seed,'placed',len(I),'of',len(names),f"position error {q['position']:.4f} m",flush=True); open(F/'cmp.jsonl','a').write(json.dumps(q)+'\n')
print('DONE',flush=True)
