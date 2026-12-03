# Image panels for the four example transitions (set A run 0). Labels are added in fig_cases.tex.
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from config import ROOT as U, OUTLINES as O   # set TREECROWN_ROOT to the data folder
os.chdir(HERE)                                 # panels are written next to the .tex files
SPAN="#C9771A"; COLS=["#0B5CAD","#3C7A3A","#7B4FA0","#2A8C8C"]
cases=[("r02_c03",4125,4127),("r04_c03",575,578),("r02_c03",4074,4075),("r03_c00",1409,1428)]
for r,(tile,a,b) in enumerate(cases,1):
    T=np.load(f"{U}/tiles/z3/{tile}.npz"); img=T["sept02"].astype(float)/255; cid=T["crown_id"].astype(np.int64)
    pair=np.isin(cid,[a,b]); ys,xs=np.nonzero(pair)
    half=int(max(ys.max()-ys.min(),xs.max()-xs.min())/2+18); cy=int(np.clip((ys.min()+ys.max())//2,half,1024-half)); cx=int(np.clip((xs.min()+xs.max())//2,half,1024-half))
    sl=(slice(cy-half,cy+half),slice(cx-half,cx+half)); im=img[sl]; pm=pair[sl]; base=np.where(pm[...,None],im,im*0.45)
    for j,(lab,step) in enumerate([(None,None),("R0f_test",32),("R0f_dense_test",16)]):
        fig=plt.figure(figsize=(2,2)); A=fig.add_axes([0,0,1,1]); A.imshow(base)
        if lab is None:
            for c in (a,b): A.contour((cid==c)[sl],levels=[0.5],colors="white",linewidths=1.8,linestyles=[(0,(4,2.5))])
        else:
            L=np.kron(np.load(f"{O}/{lab}_z3_{tile}.npz")["outlines"].astype(np.int64),np.ones((2,2),np.int64))[sl]
            ids,cnt=np.unique(L[pm],return_counts=True)
            keep=[i for i,n in zip(ids,cnt) if i>0 and max(((L==i)&(cid[sl]==a)).sum()/(cid[sl]==a).sum(),((L==i)&(cid[sl]==b)).sum()/(cid[sl]==b).sum())>=0.2 and n>=0.3*(L==i).sum()]
            span=[i for i in keep if ((L==i)&(cid[sl]==a)).sum()>=0.5*(cid[sl]==a).sum() and ((L==i)&(cid[sl]==b)).sum()>=0.5*(cid[sl]==b).sum()]
            k=0
            for i in keep:
                col=SPAN if i in span else COLS[k%4]; k+= i not in span
                m=L==i; ov=np.zeros((*m.shape,4)); ov[m]=(*matplotlib.colors.to_rgb(col),0.42); A.imshow(ov); A.contour(m,levels=[0.5],colors=col,linewidths=1.6)
            for c in (a,b): A.contour((cid==c)[sl],levels=[0.5],colors="white",linewidths=1.0,linestyles=[(0,(4,2.5))])
            g=np.arange(16,1024,step); gx,gy=np.meshgrid(g,g); kk=(gx>=cx-half)&(gx<cx+half)&(gy>=cy-half)&(gy<cy+half)
            A.scatter(gx[kk]-(cx-half),gy[kk]-(cy-half),s=9,c="white",edgecolors="black",linewidths=0.4,zorder=5)
        A.set_xlim(0,2*half); A.set_ylim(2*half,0); A.set_axis_off()
        plt.savefig(f"case_{r}_{j}.png",dpi=250); plt.close(fig)
print("ok")
