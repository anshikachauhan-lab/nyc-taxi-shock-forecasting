import argparse, os
_ap = argparse.ArgumentParser(description="Recreate the blog figures")
_ap.add_argument("--panel", default="data/panel.parquet")
_ap.add_argument("--preds", default="results/preds", help="folder of h24__*.npy files from src/run.py")
_ap.add_argument("--out", default="results/blog_figures")
_A = _ap.parse_args(); os.makedirs(_A.out, exist_ok=True)
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,PowerNorm
P=pd.read_parquet(_A.panel)
H=P.groupby('hour').pickups.sum()
df=H.to_frame('p'); df['d']=df.index.normalize(); df['h']=df.index.hour
M=df.pivot_table(index='h',columns='d',values='p',aggfunc='sum').fillna(0)
INK='#121416'
cm=LinearSegmentedColormap.from_list('taxi',[INK,'#3a2f00','#8a6a00','#E0A800','#FFD84D','#FFF4C2'])
def checker(fig,y,h):
    ax=fig.add_axes([0,y,1,h]);ax.axis('off')
    n=120;a=np.indices((2,n)).sum(0)%2
    ax.imshow(a,cmap=LinearSegmentedColormap.from_list('c',[INK,'#E0A800']),aspect='auto',interpolation='nearest')
# Option A: hour x day heatmap
fig=plt.figure(figsize=(14,5.6),facecolor=INK)
ax=fig.add_axes([0.085,0.12,0.88,0.50]); ax.set_facecolor(INK)
ax.imshow(M.values,aspect='auto',cmap=cm,norm=PowerNorm(0.55,vmin=0,vmax=np.percentile(M.values,99.5)),origin='upper',interpolation='nearest',
 extent=[0,M.shape[1],24,0])
yrs=[i for i,d in enumerate(M.columns) if d.month==1 and d.day==1]
ax.set_xticks(yrs); ax.set_xticklabels([M.columns[i].year for i in yrs],color='#BBBBBB',fontsize=11)
ax.set_yticks([0,6,12,18,24]); ax.set_yticklabels(['midnight','6 am','noon','6 pm','midnight'],color='#BBBBBB',fontsize=10)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
i=list(M.columns).index(pd.Timestamp('2020-03-15'))
ax.annotate('the city stops\nMarch 2020',xy=(i+10,12),xytext=(i+120,4.5),color='white',fontsize=12,weight='bold',arrowprops=dict(arrowstyle='->',color='white',lw=1.4))
fig.text(0.04,0.86,'When the City Stopped',color='white',fontsize=30,weight='bold',family='DejaVu Sans')
fig.text(0.04,0.77,'Every hour of NYC yellow-taxi pickups, 2018–2024  ·  brighter = busier',color='#D8D8D8',fontsize=14)
checker(fig,0.0,0.035)
fig.savefig(_A.out+'/00_header_v2.png',facecolor=INK,dpi=150); plt.close()

# Option B: calendar rings - one row per year, daily totals
D=H.resample('D').sum()
fig=plt.figure(figsize=(14,5.6),facecolor=INK)
ax=fig.add_axes([0.10,0.12,0.86,0.56]);ax.set_facecolor(INK)
yrs=sorted(D.index.year.unique())
A=np.full((len(yrs),366),np.nan)
for r,yv in enumerate(yrs):
    s=D[D.index.year==yv]; A[r,s.index.dayofyear-1]=s.values
ax.imshow(A,aspect='auto',cmap=cm,norm=PowerNorm(0.6,vmin=0,vmax=np.nanpercentile(A,99.5)),interpolation='nearest')
ax.set_yticks(range(len(yrs)));ax.set_yticklabels(yrs,color='#CCCCCC',fontsize=12)
mstart=[pd.Timestamp(2021,m,1).dayofyear-1 for m in range(1,13)]
ax.set_xticks(mstart);ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],color='#CCCCCC',fontsize=11)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.annotate('March 2020',xy=(80,2),xytext=(150,-0.9),color='white',fontsize=12,weight='bold',arrowprops=dict(arrowstyle='->',color='white'),annotation_clip=False)
fig.text(0.04,0.86,'When the City Stopped',color='white',fontsize=30,weight='bold')
fig.text(0.04,0.78,'Daily NYC yellow-taxi pickups, one row per year  ·  brighter = busier',color='#D8D8D8',fontsize=14)
checker(fig,0.0,0.035)
fig.savefig(_A.out+'/00_header_v3.png',facecolor=INK,dpi=150); plt.close()
