"""Extra analyses beyond the blog (all 24 hours ahead, same 4,825,300 scored zone-hours).

Usage:
    python scripts/extra_analyses.py --panel data/panel.parquet --preds results/preds --out results/extra

--preds is the folder of h24__*.npy prediction files written by `python src/run.py --stage all`
(or by the notebook). Each file is a flat float array of length hours x zones, hour-major,
NaN where a model made no forecast.
"""
import argparse, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--panel', default='data/panel.parquet')
ap.add_argument('--preds', default='results/preds')
ap.add_argument('--out', default='results/extra')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

P = pd.read_parquet(a.panel).sort_values(['hour', 'PULocationID']).reset_index(drop=True)
y = P.pickups.to_numpy(float); hrs = P.hour.to_numpy(); dst = P.dst_transition_hour.to_numpy()
zid = P.PULocationID.to_numpy(); grp = P.zone_group.to_numpy()
zname = P.drop_duplicates('PULocationID').set_index('PULocationID')['Zone'] if 'Zone' in P else None
K = {'Seasonal naive': 'seasonal_naive_same_hour_last_week', 'LightGBM raw': 'gbm_raw_static',
     'LightGBM normalised': 'gbm_normalized_static', 'LightGBM tuned': 'gbm_normalized_tuned_static',
     'Retrain 6m/12m': 'gbm_normalized_retrain_every_6_months_last_12_months',
     'Retrain 3m/6m': 'gbm_normalized_retrain_every_3_months_last_6_months',
     'Drift-triggered': 'gbm_normalized_drift_triggered_retrain',
     'Chronos': 'chronos_bolt_small_zero_shot', 'Blend 50/50': 'blend_50_chronos_50_tuned_gbm'}
PR = {k: np.load(f'{a.preds}/h24__{v}.npy').astype(float) for k, v in K.items()}
common = ~dst & (hrs >= np.datetime64('2019-07-01'))
for v in PR.values(): common &= ~np.isnan(v)
PER = {'Pre-shock': ('2019-07-01', '2020-03-01'), 'Shock': ('2020-03-01', '2021-01-01'),
       'Recovery': ('2021-01-01', '2023-01-01'), 'New normal': ('2023-01-01', '2025-01-01')}
per = np.full(len(y), '', dtype=object)
for n, (s, e) in PER.items(): per[(hrs >= np.datetime64(s)) & (hrs < np.datetime64(e))] = n
m = common
D = pd.DataFrame({'per': per[m], 'grp': grp[m], 'zone': zid[m], 'y': y[m],
                  'hod': pd.DatetimeIndex(hrs[m]).hour, 'month': pd.DatetimeIndex(hrs[m]).to_period('M').astype(str),
                  'hol': P.is_holiday.to_numpy()[m] if 'is_holiday' in P else False})
for k in K: D['ae_' + k] = np.abs(y[m] - PR[k][m]); D['se_' + k] = PR[k][m] - y[m]
order = list(PER)
def wape(g, k): return g['ae_' + k].sum() / g['y'].sum()

# 1. WAPE by zone group x period, every model
rows = [{'model': k, 'zone_group': gname, 'period': p, 'wape': round(wape(g, k), 4)}
        for (p, gname), g in D.groupby(['per', 'grp']) for k in K]
t1 = pd.DataFrame(rows).pivot_table(index=['zone_group', 'model'], columns='period', values='wape')[order]
t1.to_csv(f'{a.out}/wape_by_zone_group_all_models.csv')

# 2. Bias: total (forecast - actual) / total actual. Positive = over-forecast
rows = [{'model': k, 'period': p, 'bias': round(g['se_' + k].sum() / g['y'].sum(), 4)} for p, g in D.groupby('per') for k in K]
t2 = pd.DataFrame(rows).pivot(index='model', columns='period', values='bias')[order].loc[list(K)]
t2.to_csv(f'{a.out}/bias_by_period.csv')

# 3. Hour-of-day error profile, tuned LightGBM vs Chronos
t3 = pd.DataFrame({f'{k} | {p}': D[D.per == p].groupby('hod').apply(lambda g: wape(g, k))
                   for k in ['LightGBM tuned', 'Chronos'] for p in ['Pre-shock', 'Shock', 'New normal']}).round(4)
t3.to_csv(f'{a.out}/wape_by_hour_of_day.csv')

# 4. Holidays vs other days
rows = [{'model': k, 'period': p, 'holiday': bool(h), 'wape': round(wape(g, k), 4), 'zone_hours': len(g)}
        for (p, h), g in D.groupby(['per', 'hol']) for k in ['Seasonal naive', 'LightGBM tuned', 'Chronos', 'Blend 50/50']]
t4 = pd.DataFrame(rows); t4.to_csv(f'{a.out}/wape_holidays.csv', index=False)

# 5. Blend-weight sensitivity (exploratory, NOT used to choose the 50/50 weight)
ch, gb = PR['Chronos'][m], PR['LightGBM tuned'][m]
rows = []
for w in np.round(np.arange(0, 1.01, 0.1), 1):
    f = w * ch + (1 - w) * gb
    for p in order:
        mm = D.per.to_numpy() == p
        rows.append({'chronos_weight': w, 'period': p, 'wape': round(np.abs(D.y.to_numpy()[mm] - f[mm]).sum() / D.y.to_numpy()[mm].sum(), 4)})
t5 = pd.DataFrame(rows).pivot(index='chronos_weight', columns='period', values='wape')[order]
t5.to_csv(f'{a.out}/blend_weight_sensitivity.csv')

# 6. Per-zone WAPE, pre-shock vs new normal
rows = []
for z, g in D.groupby('zone'):
    r = {'zone_id': z, 'zone': zname.get(z, '') if zname is not None else '', 'zone_group': g.grp.iloc[0]}
    for p in ['Pre-shock', 'Shock', 'New normal']:
        gg = g[g.per == p]; r[f'mean_pickups_{p}'] = round(gg.y.mean(), 2)
        for k in ['LightGBM tuned', 'Chronos']: r[f'wape_{k}_{p}'] = round(wape(gg, k), 4)
    rows.append(r)
t6 = pd.DataFrame(rows); t6['change_LightGBM_pre_to_new'] = (t6['wape_LightGBM tuned_New normal'] - t6['wape_LightGBM tuned_Pre-shock']).round(4)
t6.sort_values('change_LightGBM_pre_to_new', ascending=False).to_csv(f'{a.out}/wape_by_zone.csv', index=False)

# 7. Monthly WAPE, every model
t7 = D.groupby('month').apply(lambda g: pd.Series({k: wape(g, k) for k in K})).round(4)
t7.to_csv(f'{a.out}/monthly_wape_all_models.csv')

# ---------- figures ----------
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 140, 'savefig.bbox': 'tight',
                     'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
SL, YL, TL, GR = '#3A434C', '#E0A800', '#1B7F79', '#9AA3AB'
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, p in zip(axs, ['Pre-shock', 'Shock', 'New normal']):
    ax.plot(t3.index, t3[f'LightGBM tuned | {p}'], color=SL, lw=2, label='LightGBM tuned')
    ax.plot(t3.index, t3[f'Chronos | {p}'], color=YL, lw=2, label='Chronos')
    ax.set_title(p); ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlabel('hour of day')
axs[0].set_ylabel('WAPE'); axs[0].legend(frameon=False)
fig.suptitle('Error by hour of day', x=0.01, ha='left', weight='bold'); fig.savefig(f'{a.out}/fig_wape_by_hour.png'); plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
for p, c in zip(order, [GR, '#C8463B', TL, SL]): ax.plot(t5.index, t5[p], 'o-', color=c, lw=2, label=p)
ax.axvline(0.5, color='#888', ls='--', lw=1); ax.text(0.51, ax.get_ylim()[1] * 0.97, 'fixed in proposal', fontsize=9, color='#555', va='top')
ax.set_xlabel('weight on Chronos (0 = LightGBM only, 1 = Chronos only)'); ax.set_ylabel('WAPE'); ax.legend(frameon=False, ncol=4, fontsize=9)
ax.set_title('Blend-weight sensitivity (exploratory, chosen after the fact would be cheating)'); fig.savefig(f'{a.out}/fig_blend_weight.png'); plt.close()

fig, ax = plt.subplots(figsize=(10, 4)); x = np.arange(len(order)); w = 0.2
for i, (k, c) in enumerate(zip(['Seasonal naive', 'LightGBM tuned', 'Chronos', 'Blend 50/50'], [GR, SL, YL, TL])):
    ax.bar(x + (i - 1.5) * w, t2.loc[k, order], w, color=c, label=k)
ax.axhline(0, color='#333', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylabel('(forecast − actual) ÷ actual')
ax.legend(frameon=False, ncol=4, fontsize=9); ax.set_title('Bias: positive = forecasting more pickups than happened'); fig.savefig(f'{a.out}/fig_bias.png'); plt.close()

for name, t in [('WAPE by zone group', t1), ('Bias', t2), ('Blend weight', t5)]: print('\n==', name); print(t.to_string())
print('\n== holidays'); print(t4.pivot_table(index=['model', 'holiday'], columns='period', values='wape')[order].to_string())
print('\n== top zones'); print(t6.sort_values('change_LightGBM_pre_to_new', ascending=False).head(8)[['zone', 'zone_group', 'mean_pickups_Pre-shock', 'mean_pickups_New normal', 'wape_LightGBM tuned_Pre-shock', 'wape_LightGBM tuned_New normal']].to_string())
