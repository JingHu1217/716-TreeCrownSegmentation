# Image panels for the coverage-vs-IoU figure (test tile r02_c00, crowns 1317/1318, set A run 0, 1.6 m).
# ivc_ref.png: reference crowns only; ivc_pred.png: predicted crown P over the reference crowns. Text is added in the .tex.
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from config import ROOT as U, OUTLINES as O   # set TREECROWN_ROOT to the data folder
os.chdir(HERE)                                 # panels are written next to the .tex files
P_COL="#C9771A"; tl,a,b="r02_c00",1317,1318
T=np.load(f"{U}/tiles/z3/{tl}.npz"); img=T["sept02"].astype(float)/255; cid=T["crown_id"].astype(np.int64)
L=np.kron(np.load(f"{O}/R0f_test_z3_{tl}.npz")["outlines"].astype(np.int64),np.ones((2,2),np.int64))
ids,c=np.unique(L[cid==a],return_counts=True); p=ids[np.argmax(np.where(ids>0,c,0))]; P=L==p
ys,xs=np.nonzero(P|np.isin(cid,[a,b])); h=int(max(np.ptp(ys),np.ptp(xs))/2+18); cy=(ys.min()+ys.max())//2; cx=(xs.min()+xs.max())//2
sl=(slice(cy-h,cy+h),slice(cx-h,cx+h)); sm=lambda m: ndi.gaussian_filter(m.astype(float),1.5)
keep=(P|np.isin(cid,[a,b]))[sl]; base=np.where(keep[...,None],img[sl],img[sl]*0.45); n=base.shape[0]; cen={}
def refs(ax):
    for cc,lab in [(a,"A"),(b,"B")]:
        m=sm((cid==cc)[sl]); ax.contour(m,levels=[0.5],colors="white",linewidths=1.6,linestyles=[(0,(4,2.5))])
        y,x=ndi.center_of_mass(m>0.5); cen[lab]=(x/n,1-y/n)
for name,withP in [("ivc_ref.png",False),("ivc_pred.png",True)]:
    fig=plt.figure(figsize=(3,3)); ax=fig.add_axes([0,0,1,1]); ax.imshow(base,interpolation="lanczos")
    if withP:
        mP=sm(P[sl]); ov=np.zeros((*mP.shape,4)); ov[mP>0.5]=(*matplotlib.colors.to_rgb(P_COL),0.35)
        ax.imshow(ov,interpolation="bilinear"); ax.contour(mP,levels=[0.5],colors=P_COL,linewidths=2.0)
    refs(ax); ax.set_axis_off(); plt.savefig(name,dpi=300); plt.close(fig)
print({k:(round(v[0],3),round(v[1],3)) for k,v in cen.items()})
