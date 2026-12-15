"""Chapter 16, cause test for the failed check M3: which tetrahedra near the cluster are left inside, and what evidence
they carry. Run from the repository root: python labs/ch16/diag_m3.py"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, labs.ch16.surfaces as M
# instrument: copy visibility but return internals
rng=np.random.default_rng(16); W=M.room(rng); E=np.array([[1.0,2.0,1.5],[2.0,1.0,1.5],[2.0,3.0,1.5]])
O=E[rng.integers(0,3,len(W))]; c=np.array([3.5,2.0,1.5]); K=c+rng.normal(0,0.03,(300,3))
patch=(np.abs(W[:,0]-4)<0.01)&(np.abs(W[:,1]-2)<0.4)&(np.abs(W[:,2]-1.5)<0.4)
P=np.r_[W,K]; Org=np.r_[O,np.repeat(E[:1],300,0)]; Org[:len(W)][patch]=E[0]
wn=np.ones(len(P),np.int64); wn[:len(W)][patch]=10
# monkeypatch maximum_flow to capture
cap={}
orig=M.maximum_flow
def mf(C,s,t,method):
    r=orig(C,s,t,method=method); cap['C']=C; cap['F']=r.flow; return r
M.maximum_flow=mf
origD=M.Delaunay
def D_(X):
    d=origD(X); cap['D']=d; return d
M.Delaunay=D_
M.STEP_PER_SPACING = 0.5                     # the 2.5 cm step of the failed run (0.5 x 5 cm)
V,F=M.visibility(P,Org,wn,0.05)
C=cap['C'].tocsr(); D=cap['D']; m=len(D.simplices)
src=np.asarray(C[m, :m].todense()).ravel(); snk=np.asarray(C[:m, m+1].todense()).ravel()
cen=D.points[D.simplices].mean(1); near=np.linalg.norm(cen-c,axis=1)<0.08
R=(C-cap['F']).tocsr(); R.data[R.data<0]=0; R.eliminate_zeros()
from scipy.sparse.csgraph import breadth_first_order
out=np.zeros(m+2,bool); out[breadth_first_order(R,m,directed=True,return_predecessors=False)]=True; out=out[:m]
ins=near&~out
print('tets near cluster',near.sum(),'inside',ins.sum())
print('inside near: src==0',(src[ins]==0).sum(),' snk>0',(snk[ins]>0).sum(), 'src mean',src[ins].mean().round(2),'snk mean',snk[ins].mean().round(2))
print('outside near: src==0',(src[near&out]==0).sum(), 'of', (near&out).sum())
