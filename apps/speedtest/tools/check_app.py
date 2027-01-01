"""python check_app.py LIBRARY DATA     Does App/xfeat.cpp give what ONNX Runtime gives from Python? LIBRARY: xfeat.cpp built as a shared library on Linux against Microsoft.ML.OnnxRuntime from NuGet."""
import sys
import ctypes as C,numpy as np,cv2,json,onnxruntime as o
D=sys.argv[2]+'/';x=C.CDLL(sys.argv[1]);x.xfeat_new.restype=C.c_void_p;x.xfeat_match.argtypes=[C.c_void_p]+[C.c_void_p]*2+[C.c_int]*2+[C.c_void_p]*2
P=json.load(open(D+'pairs.json'));e=C.create_string_buffer(256);ld=lambda n:cv2.imread(D+n+'.png').astype(np.float32).sum(2)/3
S={f:o.InferenceSession(D+f+'.onnx',providers=['CPUExecutionProvider']) for f in('xfeat','nearest','lighterglue')}
for f,k,n in(('nearest',0,4096),('lighterglue',1,4096),('lighterglue',1,1024),('lighterglue_1024',2,1024),('lighterglue_2048',2,2048)):
    h=x.xfeat_new((D+'xfeat.onnx').encode(),(D+f+'.onnx').encode(),k,n,2,0,0,e);assert h,e.value
    r=[]
    for p in P[:6]:
        a,b=(np.ascontiguousarray(ld(p[q])) for q in'ab');out=np.zeros((4096,4),np.float32);m=x.xfeat_match(h,a.ctypes.data,b.ctypes.data,a.shape[1],a.shape[0],out.ctypes.data,C.addressof(e));assert m>=0,e.value
        G=[]
        for i in(a,b):u,d,s=S['xfeat'].run(None,dict(image=i[None,None]));g=s[:n]>0;G+=[u[:n][g],d[:n][g]]
        j=S['nearest' if k==0 else 'lighterglue'].run(None,dict(da=G[1],db=G[3])if k==0 else dict(zip(('pa','da','pb','db'),G)))[0]
        A=set(map(tuple,out[:m].tolist()));B=set(map(tuple,np.c_[G[0][j>=0],G[2][j[j>=0]]].tolist()));r.append((m,len(B),round(len(A&B)/max(1,len(A|B)),3)))
    print(f,n,r)
