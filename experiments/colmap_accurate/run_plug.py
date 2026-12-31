from lab import *
folder=F/'odm_data_helenenschacht/images'; pos=gps(folder); pairs=near_pairs(pos,10); db=F/'work/plug.db'; db.unlink(missing_ok=True); t=time.time()
r=core.run(db,folder,pairs,rotation='any',camera_model='OPENCV',single_camera=True); print('PLUGIN',round(time.time()-t),'s',r,flush=True)
