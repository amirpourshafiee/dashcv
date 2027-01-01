from lab import *
name,folder='helen',F/'odm_data_helenenschacht/images'; pos=gps(folder); pairs=near_pairs(pos,10); w=F/'work'
db=w/'sift.db'; db.unlink(missing_ok=True); pycolmap.Database.open(db).close(); t=time.time()
r=pycolmap.ImageReaderOptions(); r.camera_model='OPENCV'
x=pycolmap.FeatureExtractionOptions(); x.use_gpu=False
if hasattr(x,'max_image_size'): x.max_image_size=1600
else: x.sift.max_image_size=1600
pycolmap.extract_features(db,folder,camera_mode=pycolmap.CameraMode.SINGLE,reader_options=r,extraction_options=x)
t1=time.time(); pf=w/'pairs.txt'; pf.write_text(''.join(f'{a} {b}\n' for a,b in pairs)); g=pycolmap.ImportedPairingOptions(); g.match_list_path=pf
mo=pycolmap.FeatureMatchingOptions(); mo.use_gpu=False; vo=pycolmap.TwoViewGeometryOptions(); vo.ransac.random_seed=0
pycolmap.match_image_pairs(db,matching_options=mo,pairing_options=g,verification_options=vo); t2=time.time(); print('extract',round(t1-t),'match',round(t2-t1),flush=True)
for s in (0,1,2):
    out=w/f'helen-sift-{s}'; shutil.rmtree(out,ignore_errors=True); out.mkdir(); t3=time.time(); po=pycolmap.IncrementalPipelineOptions(); po.random_seed=s; po.multiple_models=False; po.ba_refine_principal_point=False
    m=max(pycolmap.incremental_mapping(db,folder,out,po).values(),key=lambda r:r.num_reg_images()); n=[i for i in m.images.values() if i.has_pose]; P=np.array([i.projection_center() for i in n]); Q=np.array([pos[i.name] for i in n]); c,R,tt=align(P,Q); e=(c*P@R.T+tt)-Q
    rr=dict(var='COLMAP SIFT',seed=s,photos=len(n),of=176,points=m.num_points3D(),track=round(m.compute_mean_track_length(),2),px=round(m.compute_mean_reprojection_error(),3),rms=float(np.sqrt((e**2).sum(1).mean())),flat=float(np.sqrt((e[:,:2]**2).sum(1).mean())),up=float(np.sqrt((e[:,2]**2).mean())),join_s=round(t2-t),map_s=round(time.time()-t3),adj={}); show(rr); open(F/'sift.jsonl','a').write(json.dumps(rr)+'\n')
print('DONE')
