import argparse, os
_ap = argparse.ArgumentParser(description="Recreate the blog figures")
_ap.add_argument("--panel", default="data/panel.parquet")
_ap.add_argument("--preds", default="results/preds", help="folder of h24__*.npy files from src/run.py")
_ap.add_argument("--out", default="results/blog_figures")
_A = _ap.parse_args(); os.makedirs(_A.out, exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titleweight':'bold','axes.titlesize':14,'axes.titlelocation':'left','figure.dpi':150,'savefig.bbox':'tight','axes.edgecolor':'#555','axes.labelcolor':'#333','xtick.color':'#444','ytick.color':'#444'})
INK,SL,YL,TL,GR,RD='#1E2226','#3A434C','#E0A800','#1B7F79','#9AA3AB','#C8463B'
O=_A.out+'/'
P=pd.read_parquet(_A.panel).sort_values(['hour','PULocationID'])
hours=np.sort(P.hour.unique()); zones=np.sort(P.PULocationID.unique()); T,Z=len(hours),len(zones)
y=P.pickups.to_numpy().astype(float)
dst=P.dst_transition_hour.to_numpy(); grp=P.zone_group.to_numpy(); zid=P.PULocationID.to_numpy()
hrs=P.hour.to_numpy()
pr=lambda k: np.load(f'{_A.preds}/h24__{k}.npy').astype(float)
K={'SN':'seasonal_naive_same_hour_last_week','RAW':'gbm_raw_static','GBM':'gbm_normalized_static','TUN':'gbm_normalized_tuned_static','CH':'chronos_bolt_small_zero_shot','BL':'blend_50_chronos_50_tuned_gbm'}
PR={k:pr(v) for k,v in K.items()}
common=~dst & (hrs>=np.datetime64('2019-07-01'))
for v in PR.values(): common&=~np.isnan(v)
print('common',common.sum())
SHOCK=(pd.Timestamp('2020-03-01'),pd.Timestamp('2021-01-01'))
def sh(ax):
    ax.axvspan(*SHOCK,color=RD,alpha=.07,lw=0)

# 0 header
d=P.groupby('hour').pickups.sum().resample('D').sum().rolling(7).mean()
fig,ax=plt.subplots(figsize=(12,4.2)); fig.patch.set_facecolor(INK); ax.set_facecolor(INK)
ax.fill_between(d.index,d.values/1e3,color=YL,alpha=.9,lw=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks([]);ax.set_yticks([]); ax.set_ylim(0,d.max()/1e3*1.75)
ax.text(0.015,0.86,'NYC yellow-taxi pickups per day, 2018–2024',transform=ax.transAxes,color='white',fontsize=17,weight='bold')
ax.text(0.015,0.75,'One city, one shock, and the models that had to forecast through it',transform=ax.transAxes,color='#CCCCCC',fontsize=13)
ax.annotate('March 2020',xy=(pd.Timestamp('2020-04-10'),12),xytext=(pd.Timestamp('2020-09-01'),200),color='white',fontsize=12,arrowprops=dict(arrowstyle='->',color='white'))
fig.savefig(O+'00_header_v1.png',facecolor=INK); plt.close()

# 1 daily
fig,ax=plt.subplots(figsize=(11,4)); sh(ax)
ax.plot(d.index,d.values/1e3,color=SL,lw=1.6)
ax.set_title('Daily pickups in the 100 busiest zones (7-day average)'); ax.set_ylabel('thousand pickups / day')
ax.text(pd.Timestamp('2020-03-20'),265,'shock\n(Mar–Dec 2020)',color=RD,fontsize=11)
ax.set_ylim(0,330); fig.savefig(O+'01_daily_pickups.png'); plt.close()

# 2 typical week
def week(z,start):
    s=P[(P.PULocationID==z)&(P.hour>=start)&(P.hour<pd.Timestamp(start)+pd.Timedelta(days=28))]
    s=s.assign(k=s.hour.dt.dayofweek*24+s.hour.dt.hour).groupby('k').pickups.mean(); return s
names={132:'JFK Airport',237:'Upper East Side South',70:'East Elmhurst'}
fig,axs=plt.subplots(1,3,figsize=(14,3.6),sharex=True)
for ax,(z,n) in zip(axs,names.items()):
    a=week(z,'2019-09-02'); b=week(z,'2023-09-04')
    ax.plot(a.index,a.values,color=GR,lw=1.6,label='Sep 2019'); ax.plot(b.index,b.values,color=TL,lw=1.8,label='Sep 2023')
    ax.set_title(n,fontsize=13); ax.set_xticks(range(0,168,24)); ax.set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],fontsize=10)
axs[0].set_ylabel('avg pickups / hour'); axs[0].legend(frameon=False,fontsize=10)
fig.suptitle('A typical week, before and after: level shift, new shape, structural break',x=0.01,ha='left',weight='bold',fontsize=14,y=1.04)
fig.savefig(O+'02_typical_week.png'); plt.close()

# 3 pipeline
fig,ax=plt.subplots(figsize=(13,2.6)); ax.axis('off')
steps=['TLC trip files\n2018–2024\n362 M trips','Clean &\naggregate\n100 zones × hours','Features at the\nforecast origin\n(+ leakage check)','Models\nbaselines · LightGBM\nretraining · Chronos','Evaluate\nWAPE by period\nDM tests · drift']
for i,s in enumerate(steps):
    x=i*2.6; ax.add_patch(matplotlib.patches.FancyBboxPatch((x,0),2.2,1.6,boxstyle='round,pad=0.05,rounding_size=0.15',fc='#F1F3F5',ec=SL,lw=1.2))
    ax.text(x+1.1,0.8,s,ha='center',va='center',fontsize=11,color=INK)
    if i<4: ax.annotate('',xy=(x+2.55,0.8),xytext=(x+2.25,0.8),arrowprops=dict(arrowstyle='-|>',color=SL,lw=1.5))
ax.set_xlim(-0.1,12.9); ax.set_ylim(-0.1,1.8); fig.savefig(O+'03_pipeline.png'); plt.close()

# 4 timeline
fig,ax=plt.subplots(figsize=(12,2.3)); ax.axis('off')
segs=[('Train\n2018 – Mar 19','2018-01-01','2019-04-01',GR),('Val.','2019-04-01','2019-07-01','#6C7A86'),
 ('Pre','2019-07-01','2020-03-01',SL),('Shock','2020-03-01','2021-01-01',RD),('Recovery\n2021–22','2021-01-01','2023-01-01',TL),('New normal\n2023–24','2023-01-01','2025-01-01',SL)]
for n,a,b,c in segs:
    a,b=mdates.date2num(pd.Timestamp(a)),mdates.date2num(pd.Timestamp(b))
    ax.add_patch(matplotlib.patches.Rectangle((a,0),b-a-8,1,fc=c,ec='none')); ax.text((a+b)/2,0.5,n,ha='center',va='center',color='white',fontsize=10.5,weight='bold')
x0,x1=mdates.date2num(pd.Timestamp('2018-01-01')),mdates.date2num(pd.Timestamp('2025-01-01'))
ax.annotate('',xy=(mdates.date2num(pd.Timestamp('2019-07-01')),1.25),xytext=(x0,1.25),arrowprops=dict(arrowstyle='<->',color=INK))
ax.text(x0,1.35,'model development\n(final fit Jan 2018 – Jun 2019)',fontsize=10)
ax.annotate('',xy=(x1,1.25),xytext=(mdates.date2num(pd.Timestamp('2019-07-01')),1.25),arrowprops=dict(arrowstyle='<->',color=INK))
ax.text(mdates.date2num(pd.Timestamp('2020-06-01')),1.35,'test: Jul 2019 – Dec 2024 (66 months), never used to choose anything',fontsize=10)
ax.text(mdates.date2num(pd.Timestamp('2019-07-01')),-0.35,'Val. = validation (Apr–Jun 2019) · Pre = pre-shock (Jul 2019 – Feb 2020)',fontsize=9.5,color='#555')
ax.set_xlim(x0,x1); ax.set_ylim(-0.5,1.9); fig.savefig(O+'04_timeline.png'); plt.close()

# 5 period bars
per=['Pre-shock','Shock','Recovery','New normal']
vals={'Seasonal naive':[0.203,0.360,0.213,0.238],'LightGBM (tuned)':[0.135,0.285,0.163,0.175],'Chronos-Bolt (zero-shot)':[0.158,0.242,0.170,0.186],'Blend 50/50':[0.137,0.251,0.157,0.171]}
cols=[GR,SL,YL,TL]; fig,ax=plt.subplots(figsize=(11,4.6)); w=0.2; x=np.arange(4)
for i,(k,v) in enumerate(vals.items()):
    b=ax.bar(x+(i-1.5)*w,v,w,color=cols[i],label=k)
    for r,vv in zip(b,v): ax.text(r.get_x()+r.get_width()/2,vv+0.004,f'{vv:.3f}',ha='center',fontsize=8.5,color=INK)
ax.set_xticks(x);ax.set_xticklabels(per); ax.set_ylabel('WAPE (lower is better)'); ax.set_ylim(0,0.4)
ax.set_title('Forecast error by period, 24 hours ahead'); ax.legend(frameon=False,ncol=4,fontsize=10,loc='upper center',bbox_to_anchor=(0.5,-0.1))
fig.savefig(O+'05_wape_by_period.png'); plt.close()

# 6 raw vs normalized h168 + h24
fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True)
for ax,(t,sn,raw,nor) in zip(axs,[('24 hours ahead',[0.360,0.238],[0.331,0.188],[0.289,0.183]),('1 week (168 hours) ahead',[0.360,0.238],[0.541,0.291],[0.400,0.212])]):
    x=np.arange(2)
    for i,(lab,v,c) in enumerate([('Seasonal naive',sn,GR),('LightGBM, raw counts',raw,RD),('LightGBM, normalised',nor,SL)]):
        b=ax.bar(x+(i-1)*0.26,v,0.26,color=c,label=lab)
        for r,vv in zip(b,v): ax.text(r.get_x()+r.get_width()/2,vv+0.006,f'{vv:.3f}',ha='center',fontsize=9)
    ax.set_xticks(x);ax.set_xticklabels(['Shock (2020)','New normal (2023–24)']); ax.set_title(t,fontsize=13)
axs[0].set_ylabel('WAPE'); axs[0].set_ylim(0,0.62); axs[1].legend(frameon=False,fontsize=10)
fig.suptitle('Normalising by recent level: small gain at 24 h, large gain at 1 week',x=0.01,ha='left',weight='bold',fontsize=14,y=1.03)
fig.savefig(O+'06_raw_vs_normalised.png'); plt.close()

# 7 tuning
tu=pd.DataFrame({'lab':['Team\n63 leaves\n300 trees','31 leaves','63 leaves','127 leaves','63 leaves\nmin 500/leaf','255 leaves\nmin 500/leaf\n(chosen)'],
 'tr':[0.131,0.130,0.126,0.122,0.125,0.119],'va':[0.131,0.130,0.128,0.126,0.127,0.124]})
fig,ax=plt.subplots(figsize=(11,4)); x=np.arange(len(tu))
ax.plot(x,tu.tr,'o-',color=SL,lw=2,label='training WAPE'); ax.plot(x,tu.va,'s-',color=YL,lw=2,label='validation WAPE (Apr–Jun 2019)')
ax.set_xticks(x); ax.set_xticklabels(tu.lab,fontsize=9.5); ax.set_ylim(0.115,0.135); ax.legend(frameon=False)
ax.set_title('Tuning: both errors fall together, so the team model was underfitting'); ax.set_ylabel('WAPE')
ax.annotate('no train/val gap,\nboth high = high bias',xy=(0,0.131),xytext=(0.6,0.1335),fontsize=10,arrowprops=dict(arrowstyle='->',color=INK))
fig.savefig(O+'07_tuning.png'); plt.close()

# 8 fan chart
q10,q90=pr('chronos_bolt_small_zero_shot_q10'),pr('chronos_bolt_small_zero_shot_q90'); med=PR['CH']
zi=237
fig,axs=plt.subplots(1,2,figsize=(13,3.8))
for ax,(a,lab) in zip(axs,[('2019-10-07','Oct 2019 (normal)'),('2020-04-06','Apr 2020 (bottom of the shock)')]):
    m=(zid==zi)&(hrs>=np.datetime64(a))&(hrs<np.datetime64(pd.Timestamp(a)+pd.Timedelta(days=7)))
    t=hrs[m]; ax.fill_between(t,q10[m],q90[m],color=YL,alpha=.35,lw=0,label='80% range (q10–q90)')
    ax.plot(t,med[m],color=YL,lw=1.8,label='Chronos median'); ax.plot(t,y[m],color=INK,lw=1.2,label='actual')
    ax.set_title(f'Upper East Side South, {lab}',fontsize=12); ax.xaxis.set_major_formatter(mdates.DateFormatter('%a'))
axs[0].set_ylabel('pickups / hour'); axs[0].legend(frameon=False,fontsize=9.5)
fig.savefig(O+'08_chronos_fan.png'); plt.close()

# 9 monthly ratio
mon=pd.DatetimeIndex(hrs).to_period('M')
df=pd.DataFrame({'m':mon[common],'y':y[common],**{k:np.abs(y[common]-PR[k][common]) for k in ['SN','TUN','CH','BL']}}).groupby('m').sum()
fig,ax=plt.subplots(figsize=(11,4)); idx=df.index.to_timestamp(); sh(ax)
ax.axhline(1,color=GR,ls='--',lw=1); ax.text(idx[0],1.01,'seasonal naive = 1.0',color='#666',fontsize=9.5)
ax.plot(idx,df.TUN/df.SN,color=SL,lw=1.8,label='LightGBM (tuned)'); ax.plot(idx,df.CH/df.SN,color=YL,lw=2,label='Chronos-Bolt (zero-shot)')
ax.set_ylim(0.4,1.1); ax.set_ylabel('error ÷ seasonal-naive error'); ax.legend(frameon=False,loc='lower right')
ax.set_title('Monthly error relative to "same hour last week" (below 1 = better)')
fig.savefig(O+'09_monthly_ratio.png'); plt.close()

# 10 noise floor
bk=['<2','2–5','5–10','10–25','25–50','50–100','100–250','250+']
fig,ax=plt.subplots(figsize=(11,4.2)); x=np.arange(8)
ax.plot(x,[0.676,0.483,0.374,0.279,0.200,0.164,0.138,0.129],'o-',color=SL,lw=2,label='LightGBM, pre-shock')
ax.plot(x,[0.840,0.567,0.398,0.286,0.221,0.178,0.157,0.138],'o-',color=YL,lw=2,label='LightGBM, new normal')
ax.plot(x,[0.725,0.446,0.297,0.196,0.132,0.093,0.064,0.045],'--',color=GR,lw=2,label='Poisson noise floor')
ax.set_xticks(x);ax.set_xticklabels(bk); ax.set_xlabel('recent average pickups per hour in the zone'); ax.set_ylabel('WAPE')
ax2=ax.twinx(); ax2.bar(x-0.17,[12.1,15.4,11.2,10.6,5.1,10.9,23.5,11.0],0.32,color=SL,alpha=.12); ax2.bar(x+0.17,[27.1,15.3,6.3,7.9,9.5,16.3,17.3,0.3],0.32,color=YL,alpha=.22)
ax2.set_ylabel('% of zone-hours (bars)',color='#777'); ax2.spines['top'].set_visible(False); ax2.set_ylim(0,60)
ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False); ax.legend(frameon=False)
ax.set_title('Error within each volume bucket barely moved; the share of near-empty hours doubled')
fig.savefig(O+'10_noise_floor.png'); plt.close()

# 11 drift
raw=PR['RAW']; mm=common
dd=pd.DataFrame({'d':pd.DatetimeIndex(hrs[mm]).floor('D'),'y':y[mm],'e':np.abs(y[mm]-raw[mm])}).groupby('d').sum()
dw=(dd.e/dd.y)
fig,ax=plt.subplots(figsize=(11,3.8)); ax.plot(dw.index,dw.clip(upper=1.5),color=SL,lw=0.8)
for a in ['2020-01-07','2020-03-16','2023-09-30','2024-01-01']: ax.axvline(pd.Timestamp(a),color=RD,lw=1.5)
ax.axvline(pd.Timestamp('2020-03-13'),color=YL,lw=1.5,ls='--')
ax.text(pd.Timestamp('2021-03-01'),1.25,'shock onset 13 Mar (dashed)\nfirst alarm 16 Mar (red)',fontsize=10)
ax.set_ylabel('daily WAPE (capped at 1.5)'); ax.set_title('Page-Hinkley drift alarms on the never-retrained raw LightGBM')
fig.savefig(O+'11_drift.png'); plt.close()

# 12 retraining cost vs error
pts=[('Never retrained (tuned)',1,0.285,0.175),('Every 6 months, last 12',11,0.276,0.177),('Every 3 months, last 6',22,0.270,0.188),('Drift-triggered',5,0.283,0.188),('Never retrained (team)',1,0.289,0.183)]
fig,axs=plt.subplots(1,2,figsize=(12,3.9),sharex=True)
for ax,j,t in [(axs[0],2,'Shock (2020) WAPE'),(axs[1],3,'New normal (2023–24) WAPE')]:
    for n,f,s,nn in pts:
        v=(s,nn)[j-2]; ax.scatter(f,v,s=70,color=SL if 'Never' in n else YL,zorder=3)
        off={'Never retrained (team)':(8,4),'Never retrained (tuned)':(-10,-16),'Drift-triggered':(8,8)}.get(n,(6,5)); ax.annotate(n,(f,v),xytext=off,textcoords='offset points',fontsize=9)
    ax.set_title(t,fontsize=12); ax.set_xlabel('model fits over 66 test months')
axs[0].axhline(0.242,color=TL,ls='--'); axs[0].text(9,0.2435,'Chronos, 0 fits: 0.242',color=TL,fontsize=9.5)
axs[0].set_ylim(0.235,0.295); axs[1].set_ylim(0.170,0.192); axs[0].set_xlim(-1,30)
fig.suptitle('More retraining bought little in the shock and cost accuracy in calm periods',x=0.01,ha='left',weight='bold',fontsize=14,y=1.04)
fig.savefig(O+'12_retraining.png'); plt.close()

# check numbers
for k in ['SN','TUN','CH','BL']:
    out=[]
    for a,b in [('2019-07-01','2020-03-01'),('2020-03-01','2021-01-01'),('2021-01-01','2023-01-01'),('2023-01-01','2025-01-01')]:
        m=common&(hrs>=np.datetime64(a))&(hrs<np.datetime64(b)); out.append(round(np.abs(y[m]-PR[k][m]).sum()/y[m].sum(),3))
    print(k,out)
