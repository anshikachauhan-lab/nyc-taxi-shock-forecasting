import argparse, os
_ap = argparse.ArgumentParser(description="Recreate the blog figures")
_ap.add_argument("--panel", default="data/panel.parquet")
_ap.add_argument("--preds", default="results/preds", help="folder of h24__*.npy files from src/run.py")
_ap.add_argument("--out", default="results/blog_figures")
_A = _ap.parse_args(); os.makedirs(_A.out, exist_ok=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='DejaVu Sans'
def tab(rows,cols,fn,title,hl=None,w=11):
    fig,ax=plt.subplots(figsize=(w,0.42*(len(rows)+2))); ax.axis('off')
    t=ax.table(cellText=rows,colLabels=cols,loc='center',cellLoc='center',colLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1,1.55)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#DDE1E5')
        if r==0: cell.set_facecolor('#1E2226'); cell.set_text_props(color='white',weight='bold')
        if c==0 and r>0: cell.set_text_props(ha='left'); cell._loc='left'
        if hl and (r,c) in hl: cell.set_facecolor('#FDF1C7'); cell.set_text_props(weight='bold')
    t.auto_set_column_width(list(range(len(cols))))
    ax.set_title(title,loc='left',weight='bold',fontsize=13)
    fig.savefig(fn,dpi=150,bbox_inches='tight'); plt.close()
rows=[['Seasonal naive (same hour last week)','0.203','0.360','0.213','0.238'],
['LightGBM, raw counts','0.146','0.331','0.173','0.188'],
['LightGBM, normalised (team settings)','0.146','0.289','0.168','0.183'],
['LightGBM, normalised, tuned','0.135','0.285','0.163','0.175'],
['Retrain every 6 months, last 12 months','0.145','0.276','0.169','0.177'],
['Retrain every 3 months, last 6 months','0.157','0.270','0.171','0.188'],
['Drift-triggered retraining','0.147','0.283','0.176','0.188'],
['Chronos-Bolt small, zero-shot','0.158','0.242','0.170','0.186'],
['Blend: 50% Chronos + 50% tuned LightGBM','0.137','0.251','0.157','0.171']]
tab(rows,['Model (24 hours ahead, WAPE)','Pre-shock','Shock','Recovery','New normal'],_A.out+'/13_final_table.png',
 'Every model on the same 4,825,300 zone-hours (best per period highlighted)',hl={(4,1),(8,2),(9,3),(9,4)})
rows=[['LightGBM normalised vs seasonal naive','better','better','better','better'],
['Tuned vs team LightGBM','better','no difference','better','better'],
['Chronos vs tuned LightGBM','worse','better (p = 0.049)','worse','worse'],
['Blend vs tuned LightGBM','no difference','better (p = 0.008)','better (p = 0.002)','no difference'],
['Retrain every 3 months vs never','worse','no difference','worse','worse'],
['Retrain every 6 months vs never','better (by 0.0015)','no difference','no difference','no difference'],
['Drift-triggered vs never','no difference','no difference','no difference','no difference']]
tab(rows,['Diebold-Mariano test (daily WAPE, p < 0.05)','Pre-shock','Shock','Recovery','New normal'],_A.out+'/14_dm_table.png','Which differences are real?')
tab([['Missing pickup time or zone','0','0%'],['Pickup time outside the file\'s own month','17,776','0.005%'],['Unknown zone (TLC IDs 264/265)','4,189,865','1.16%'],
 ['Impossible trip (drop-off before pickup, negative distance or fare)','1,700,727','0.47%'],['Total dropped','5,908,368','1.63%']],
 ['Cleaning rule','Trips dropped','Share of 362 M'],_A.out+'/15_cleaning_table.png','Trips removed during cleaning',hl={(5,0),(5,1),(5,2)})
tab([['Pickups at the origin, and 1 and 2 hours before','Most recent level and direction'],['Same hour on the latest known day; same hour 1 and 2 weeks before','Daily and weekly rhythm'],
 ['Mean of the last 24 and 168 hours','Current level of demand'],['Hour, weekday, month, holiday','Calendar (known in advance)'],['Zone ID (categorical)',"Each zone's own pattern, in one shared model"]],
 ['Feature (all known 24 h before the target)','What it captures'],_A.out+'/16_features_table.png','Model inputs')
