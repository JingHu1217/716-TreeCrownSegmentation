# Image panels for Fig. 1 (test tile r02_c03, set A run 0, 1.6 m grid). Labels are added in fig_pipeline.tex.
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from config import ROOT as U, OUTLINES as O   # set TREECROWN_ROOT to the data folder
os.chdir(HERE)                                 # panels are written next to the .tex files
BLUE,ORANGE,GREEN="#0B5CAD","#C9771A","#3C7A3A"
PAL=["#0B5CAD","#C9771A","#3C7A3A","#7B4FA0","#B3261E","#2A8C8C","#D4A62A","#8A8F98"]
tile="r02_c03"; T=np.load(f"{U}/tiles/z3/{tile}.npz"); img=T["sept02"].astype(float)/255
L=np.kron(np.load(f"{O}/R0f_test_z3_{tile}.npz")["outlines"].astype(np.int64),np.ones((2,2),np.int64))
y0,x0,S=200,120,340; sl=(slice(y0,y0+S),slice(x0,x0+S)); im=img[sl]; Lc=L[sl]
g=np.arange(16,1024,32); gx,gy=np.meshgrid(g,g); k=(gx>=x0)&(gx<x0+S)&(gy>=y0)&(gy<y0+S); gx,gy=gx[k]-x0,gy[k]-y0
sm=lambda m: ndi.gaussian_filter(m.astype(float),1.5)
def panel(fn, draw):
    fig=plt.figure(figsize=(2,2)); ax=fig.add_axes([0,0,1,1]); draw(ax); ax.set_xlim(0,S); ax.set_ylim(S,0); ax.set_axis_off()
    plt.savefig(fn,dpi=300); plt.close(fig)
def p1(ax):
    ax.imshow(im,interpolation="lanczos"); ax.scatter(gx,gy,s=14,c="white",edgecolors="black",linewidths=0.6,zorder=3)
pts=[(px,py,Lc[int(py),int(px)]) for px,py in zip(gx,gy) if Lc[int(py),int(px)]>0 and (Lc==Lc[int(py),int(px)]).sum()>3000]
sel=[];used=set()
for tx,ty in [(100,110),(240,140),(150,250)]:
    c=sorted([p for p in pts if p[2] not in used],key=lambda p:(p[0]-tx)**2+(p[1]-ty)**2)[0]; sel.append(c); used.add(c[2])
def p2(ax):
    ax.imshow(im*0.5,interpolation="lanczos"); ax.scatter(gx,gy,s=7,c="white",alpha=0.6,linewidths=0,zorder=3)
    for (px,py,lab),col in zip(sel,[BLUE,ORANGE,GREEN]):
        m=sm(Lc==lab); ov=np.zeros((S,S,4)); ov[m>0.5]=(*matplotlib.colors.to_rgb(col),0.5); ax.imshow(ov,interpolation="bilinear")
        ax.contour(m,levels=[0.5],colors=col,linewidths=1.6); ax.scatter([px],[py],s=40,c="white",edgecolors="black",linewidths=0.9,zorder=4)
def p3(ax):
    rng=np.random.default_rng(5); col=np.zeros((S,S,3)); a=np.zeros((S,S,1))
    for i in np.unique(Lc):
        if i==0: continue
        col[Lc==i]=matplotlib.colors.to_rgb(PAL[rng.integers(len(PAL))]); a[Lc==i]=0.5
    ax.imshow(im*(1-a)+col*a,interpolation="lanczos")
    for i in np.unique(Lc):
        if i>0: ax.contour(sm(Lc==i),levels=[0.5],colors="white",linewidths=0.6)
def p4(ax):
    ax.imshow(im,interpolation="lanczos")
    for i in np.unique(Lc):
        if i>0: ax.contour(sm(Lc==i),levels=[0.5],colors="white",linewidths=1.1)
for n,f in enumerate([p1,p2,p3,p4],1): panel(f"pipe_{n}.png",f)
print("ok")
