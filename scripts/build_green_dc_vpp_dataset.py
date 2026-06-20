from __future__ import annotations
import zipfile, json, os, textwrap, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path('/mnt/data/green_dc_vpp_dataset_package')
if OUT.exists(): shutil.rmtree(OUT)
(OUT/'data').mkdir(parents=True)
(OUT/'docs').mkdir(parents=True)
(OUT/'figures').mkdir(parents=True)
(OUT/'scripts').mkdir(parents=True)

rng = np.random.default_rng(42)

# ------------------ constants / assumptions ------------------
PV_CAPACITY_KWP = 1000.0
PUE_BASE_OTHER = 0.05  # other non-IT overhead fraction of IT power
BATTERY = {
    "E_batt_kWh": 4000.0,
    "P_batt_max_kW": 750.0,
    "SOC_min": 0.20,
    "SOC_max": 0.90,
    "SOC_reserve": 0.30,
    "SOC_initial": 0.55,
    "eta_ch": 0.95,
    "eta_dis": 0.95,
    "ramp_limit_kW_per_15min": 300.0,
    "degradation_cost_EUR_per_kWh_throughput": 0.02,
}
GRID_IMPORT_CONTRACT_LIMIT_KW = None  # calculated from baseline distribution

# ------------------ helper functions ------------------
def fill_numeric(s: pd.Series) -> pd.Series:
    return s.astype(float).interpolate(limit_direction='both').ffill().bfill()

# ------------------ 1) NLR AI/data-center load ------------------
nlr_zip = Path('/mnt/data/data.zip')
nlr_profile = '03_whole-facility_profiles/inference/simulated_data/inference_1MW_283nodes_40u_power.csv'
with zipfile.ZipFile(nlr_zip) as z:
    nlr = pd.read_csv(z.open(nlr_profile), parse_dates=['timestamp'])

nlr = nlr.set_index('timestamp').sort_index()
# resample 1-min to 15-min mean
nlr_15 = nlr.resample('15min').mean()
# shift 2018 timestamps to 2019 to align with OPSD 2019
nlr_15.index = nlr_15.index + pd.DateOffset(years=1)
nlr_15 = nlr_15[(nlr_15.index >= '2019-01-01') & (nlr_15.index < '2020-01-01')]
nlr_15['P_IT_kW'] = nlr_15['power_W'] / 1000.0
nlr_15['ai_utilization'] = nlr_15['utilization'].clip(0, 1)

# ------------------ 2) OPSD German grid/price/solar/wind ------------------
opsd_cols = [
    'utc_timestamp',
    'DE_load_actual_entsoe_transparency',
    'DE_load_forecast_entsoe_transparency',
    'DE_solar_generation_actual',
    'DE_solar_profile',
    'DE_solar_capacity',
    'DE_wind_generation_actual',
    'DE_LU_price_day_ahead',
]
opsd = pd.read_csv('/mnt/data/time_series_60min_singleindex.csv', usecols=lambda c: c in opsd_cols)
opsd['utc_timestamp'] = pd.to_datetime(opsd['utc_timestamp'], utc=True).dt.tz_convert(None)
opsd = opsd.set_index('utc_timestamp').sort_index()
opsd = opsd[(opsd.index >= '2019-01-01') & (opsd.index < '2020-01-01')]
for c in opsd.columns:
    opsd[c] = fill_numeric(opsd[c])
# resample hourly grid data to 15 min
opsd_15 = opsd.resample('15min').interpolate(method='time')
# price is market hourly; use forward fill rather than interpolation
price_hourly = opsd[['DE_LU_price_day_ahead']].resample('15min').ffill()
opsd_15['DE_LU_price_day_ahead'] = fill_numeric(price_hourly['DE_LU_price_day_ahead'])

# ------------------ 3) Cooling / thermal pattern from cold source dataset ------------------
with zipfile.ZipFile('/mnt/data/archive.zip') as z:
    cold = pd.read_csv(z.open('cold_source_control_dataset.csv'), parse_dates=['Timestamp'])
cold = cold.sort_values('Timestamp').reset_index(drop=True)
# Repeat hourly pattern to 15-min full year length
N = len(nlr_15)
idx_hour = (np.arange(N) // 4) % len(cold)
cold_rep = cold.iloc[idx_hour].reset_index(drop=True)
# normalize cooling signal for dynamic PUE/cooling ratio
cool_raw = cold_rep['Cooling_Unit_Power_Consumption(kW)'].astype(float)
amb = cold_rep['Ambient_Temperature(°C)'].astype(float)
server_workload_cold = cold_rep['Server_Workload(%)'].astype(float)
# robust normalization
cool_norm = (cool_raw - cool_raw.quantile(0.05)) / max(cool_raw.quantile(0.95) - cool_raw.quantile(0.05), 1e-6)
cool_norm = cool_norm.clip(0, 1)
amb_norm = (amb - amb.quantile(0.05)) / max(amb.quantile(0.95) - amb.quantile(0.05), 1e-6)
amb_norm = amb_norm.clip(0, 1)
# cooling ratio is deliberately modeled, not a direct measurement at MW scale
cooling_ratio = (0.12 + 0.18 * cool_norm + 0.06 * amb_norm).clip(0.10, 0.42)

# ------------------ 4) Merge all into 15-min dataset ------------------
df = pd.DataFrame(index=nlr_15.index)
df.index.name = 'timestamp'
df['P_IT_kW'] = nlr_15['P_IT_kW']
df['ai_utilization'] = nlr_15['ai_utilization']
# cooling and total load
df['cooling_dataset_server_workload_pct'] = server_workload_cold.values
df['ambient_temp_C'] = amb.values
df['inlet_temp_C'] = cold_rep['Inlet_Temperature(°C)'].astype(float).values
df['outlet_temp_C'] = cold_rep['Outlet_Temperature(°C)'].astype(float).values
df['temperature_deviation_C'] = cold_rep['Temperature_Deviation(°C)'].astype(float).values
df['chiller_usage_pct'] = cold_rep['Chiller_Usage(%)'].astype(float).values
df['ahu_usage_pct'] = cold_rep['AHU_Usage(%)'].astype(float).values
df['cooling_action_label'] = cold_rep['Cooling_Strategy_Action'].astype(str).values
df['cooling_action_id'] = cold_rep['Output'].astype(int).values
df['cooling_ratio_model'] = cooling_ratio.values
df['P_cooling_kW'] = df['P_IT_kW'] * df['cooling_ratio_model']
df['P_other_kW'] = df['P_IT_kW'] * PUE_BASE_OTHER
df['P_total_dc_kW'] = df['P_IT_kW'] + df['P_cooling_kW'] + df['P_other_kW']
df['PUE_model'] = df['P_total_dc_kW'] / df['P_IT_kW'].replace(0, np.nan)

# grid/renewable/price from OPSD
df = df.join(opsd_15, how='left')
for c in opsd_15.columns:
    df[c] = fill_numeric(df[c])
# rename / derived grid columns
df['grid_load_MW'] = df['DE_load_actual_entsoe_transparency']
df['grid_load_forecast_MW'] = df['DE_load_forecast_entsoe_transparency']
df['grid_solar_generation_MW'] = df['DE_solar_generation_actual']
df['grid_wind_generation_MW'] = df['DE_wind_generation_actual']
df['solar_profile_DE'] = df['DE_solar_profile'].clip(0, 1)
df['Ppv_kW'] = PV_CAPACITY_KWP * df['solar_profile_DE']
df['price_market_EUR_per_MWh'] = df['DE_LU_price_day_ahead']
df['price_market_EUR_per_kWh'] = df['price_market_EUR_per_MWh'] / 1000.0
# Buy price used by controller: floor negative values at zero and add no extra fees here.
df['price_buy_EUR_per_kWh'] = df['price_market_EUR_per_kWh'].clip(lower=0)
df['price_sell_EUR_per_kWh'] = 0.5 * df['price_buy_EUR_per_kWh']

# Renewable share and carbon proxy. Not measured carbon; generated proxy.
renew = (df['grid_solar_generation_MW'] + df['grid_wind_generation_MW']).clip(lower=0)
df['renewable_share_proxy'] = (renew / df['grid_load_MW'].replace(0, np.nan)).clip(0, 1)
df['carbon_gCO2_per_kWh_proxy'] = (650 - 500 * df['renewable_share_proxy']).clip(150, 650)

# base net grid import without battery/generator
df['P_net_without_battery_kW'] = (df['P_total_dc_kW'] - df['Ppv_kW']).clip(lower=-PV_CAPACITY_KWP)
df['P_import_without_battery_kW'] = df['P_net_without_battery_kW'].clip(lower=0)
df['P_export_without_battery_kW'] = (-df['P_net_without_battery_kW']).clip(lower=0)

# Forecasts: controlled bounded-noise forecasts suitable for RL observations.
for col, noise_scale, outcol in [
    ('P_total_dc_kW', 0.025, 'Pdc_forecast_kW'),
    ('Ppv_kW', 0.08, 'Ppv_forecast_kW'),
    ('price_buy_EUR_per_kWh', 0.04, 'price_forecast_EUR_per_kWh'),
]:
    noise = rng.normal(0, noise_scale, size=N)
    noise = pd.Series(noise, index=df.index).rolling(8, min_periods=1, center=True).mean().values
    df[outcol] = (df[col] * (1 + noise)).clip(lower=0)

# VPP reference: smoothed net import target with peak cap and DR cap.
net = df['P_import_without_battery_kW']
# 24h rolling median/mean, centered not allowed for causality; use trailing window.
ref = net.rolling(96, min_periods=1).mean()
# contract limit based on 90th percentile of normal imports
contract_limit = float(net.quantile(0.90))
df['grid_import_contract_limit_kW'] = contract_limit
ref = ref.clip(upper=contract_limit)

# DR events: high-price or high-grid-load days, active 16:00-18:00 UTC.
daily = pd.DataFrame(index=pd.date_range('2019-01-01','2019-12-31',freq='D'))
day_key = df.index.floor('D')
day_stats = df.groupby(day_key).agg(
    day_price_max=('price_market_EUR_per_MWh','max'),
    day_grid_load_max=('grid_load_MW','max'),
    day_net_import_max=('P_import_without_battery_kW','max')
)
price_thr = day_stats['day_price_max'].quantile(0.85)
grid_thr = day_stats['day_grid_load_max'].quantile(0.85)
stress_days = day_stats[(day_stats['day_price_max']>=price_thr) | (day_stats['day_grid_load_max']>=grid_thr)].index
# keep at most ~2 events/week by selecting Tue/Thu/Fri stress days and every 3rd if too many
df['DR_active'] = 0
for d in stress_days:
    if d.weekday() in [1,3,4]:
        start = d + pd.Timedelta(hours=16)
        end = d + pd.Timedelta(hours=18)
        df.loc[(df.index >= start) & (df.index < end),'DR_active'] = 1
# if no active (unlikely), fallback weekly Wednesdays
if df['DR_active'].sum()==0:
    for d in pd.date_range('2019-01-02','2019-12-25',freq='7D'):
        df.loc[(df.index >= d+pd.Timedelta(hours=16))&(df.index<d+pd.Timedelta(hours=18)),'DR_active']=1

# DR limits: feasible reduction target capped by battery power capability.
bess_p = BATTERY['P_batt_max_kW']
base_import = df['P_import_without_battery_kW']
dr_limit = base_import.copy()
# request a reduction: 35% of baseline or 60% of battery power, whichever is less aggressive but meaningful
reduction = np.minimum(0.35*base_import, 0.60*bess_p)
dr_limit_active = (base_import - reduction).clip(lower=0)
df['DR_import_limit_kW'] = np.where(df['DR_active'].astype(bool), dr_limit_active, np.inf)
df['DR_required_reduction_kW'] = np.where(df['DR_active'].astype(bool), reduction, 0.0)
# reference during DR must respect DR import limit
df['Pgrid_ref_kW'] = ref.values
df.loc[df['DR_active']==1, 'Pgrid_ref_kW'] = np.minimum(
    df.loc[df['DR_active']==1,'Pgrid_ref_kW'], df.loc[df['DR_active']==1,'DR_import_limit_kW']
)
# Outside DR, also cap by contract limit.
df['Pgrid_ref_kW'] = df['Pgrid_ref_kW'].clip(lower=0, upper=contract_limit)

# Time features and split
df['hour_of_day'] = df.index.hour + df.index.minute/60.0
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
# train/val/test chronological split
conditions = [df.index < '2019-07-01', (df.index >= '2019-07-01') & (df.index < '2019-10-01'), df.index >= '2019-10-01']
choices = ['train','validation','test']
df['split'] = np.select(conditions, choices, default='test')
df['scenario_id'] = 'base_inference_1MW_40u_2019'
df['source_load_file'] = 'data.zip::03_whole-facility_profiles/inference/simulated_data/inference_1MW_283nodes_40u_power.csv'
df['source_grid_file'] = 'time_series_60min_singleindex.csv::OPSD Germany 2019'
df['source_cooling_file'] = 'archive.zip::cold_source_control_dataset.csv'
df['source_pv_method'] = 'OPSD DE_solar_profile scaled to 1000 kWp'
df['source_carbon_method'] = 'Generated proxy from OPSD DE solar+wind share; not measured carbon intensity'
df['source_dr_method'] = 'Generated reproducible DR events on high-price/high-grid-load days from 16:00-18:00 UTC'

# clean unwanted raw OPSD columns? Keep important and maybe drop duplicate raw names.
keep_cols = [
    'P_IT_kW','P_cooling_kW','P_other_kW','P_total_dc_kW','PUE_model','ai_utilization',
    'Pdc_forecast_kW','Ppv_kW','Ppv_forecast_kW',
    'grid_load_MW','grid_load_forecast_MW','grid_solar_generation_MW','grid_wind_generation_MW','solar_profile_DE',
    'price_market_EUR_per_MWh','price_market_EUR_per_kWh','price_buy_EUR_per_kWh','price_sell_EUR_per_kWh','price_forecast_EUR_per_kWh',
    'renewable_share_proxy','carbon_gCO2_per_kWh_proxy',
    'ambient_temp_C','inlet_temp_C','outlet_temp_C','temperature_deviation_C','chiller_usage_pct','ahu_usage_pct','cooling_action_label','cooling_action_id','cooling_dataset_server_workload_pct','cooling_ratio_model',
    'P_net_without_battery_kW','P_import_without_battery_kW','P_export_without_battery_kW','grid_import_contract_limit_kW',
    'Pgrid_ref_kW','DR_active','DR_import_limit_kW','DR_required_reduction_kW',
    'hour_of_day','day_of_week','month','split','scenario_id','source_load_file','source_grid_file','source_cooling_file','source_pv_method','source_carbon_method','source_dr_method'
]
df_out = df[keep_cols].copy()
df_out = df_out.reset_index().rename(columns={'timestamp':'timestamp_utc'})
# ensure no NaNs except inf DR limit outside active; replace inf with blank? For CSV easier use huge cap.
df_out['DR_import_limit_kW'] = df_out['DR_import_limit_kW'].replace(np.inf, np.nan)
# Use blank outside DR? Good for clarity. no model issue; model can fill. Also add active DR limit filled with large number for model.
df_out['DR_import_limit_for_model_kW'] = df_out['DR_import_limit_kW'].fillna(1e9)

# reorder model limit near dr columns
cols = list(df_out.columns)
cols.remove('DR_import_limit_for_model_kW')
insert_after = cols.index('DR_import_limit_kW')+1
cols.insert(insert_after, 'DR_import_limit_for_model_kW')
df_out = df_out[cols]

# ------------------ data dictionary ------------------
data_dictionary = []
def dd(col, desc, unit, source, usage):
    data_dictionary.append({'column':col,'description':desc,'unit':unit,'source_or_generation':source,'recommended_use':usage})
for c in df_out.columns:
    pass
# Main entries
entries = [
('timestamp_utc','Benchmark timestamp after synchronization to 15-minute resolution','UTC datetime','Constructed 2019 timeline','index/time feature'),
('P_IT_kW','AI/data-center IT or facility workload power from NLR inference profile','kW','NLR whole-facility inference profile resampled from 1-min to 15-min','load component'),
('P_cooling_kW','Modeled cooling power scaled from the cold-source cooling dataset pattern','kW','Generated from archive.zip cold-source cooling power, ambient temperature, and P_IT_kW','cooling load'),
('P_other_kW','Modeled non-IT auxiliary facility power','kW','Generated as 5% of P_IT_kW','auxiliary load'),
('P_total_dc_kW','Total data-center electrical demand before PV/battery','kW','P_IT_kW + P_cooling_kW + P_other_kW','main data-center load'),
('PUE_model','Modeled power usage effectiveness','-','P_total_dc_kW / P_IT_kW','green data-center metric'),
('Ppv_kW','Local PV generation proxy','kW','OPSD DE_solar_profile scaled to 1000 kWp','renewable generation'),
('price_buy_EUR_per_kWh','Grid import price used by controller','EUR/kWh','OPSD DE-LU day-ahead price converted from EUR/MWh and clipped at zero','economic reward'),
('carbon_gCO2_per_kWh_proxy','Carbon intensity proxy','gCO2/kWh','Generated from German wind+solar share in OPSD; not measured carbon','carbon-aware reward'),
('Pgrid_ref_kW','VPP/grid reference import target','kW','Generated from trailing smoothed net import, contract cap, and DR cap','VPP tracking'),
('DR_active','Demand-response event flag','0/1','Generated on high-price/high-grid-load days, 16:00-18:00 UTC','VPP service'),
('DR_import_limit_kW','DR grid import limit during active DR intervals','kW','Generated feasible reduction limit from baseline import and battery power','VPP service constraint'),
('DR_import_limit_for_model_kW','DR limit with large default when inactive','kW','Generated from DR_import_limit_kW; inactive set to 1e9','model convenience'),
('grid_import_contract_limit_kW','Static grid import contract cap','kW','90th percentile of no-battery baseline import','peak shaving'),
('split','Chronological ML/RL split','category','Generated: Jan-Jun train, Jul-Sep validation, Oct-Dec test','training protocol'),
]
for e in entries: dd(*e)
# add generic entries for source columns
for col in ['ambient_temp_C','inlet_temp_C','outlet_temp_C','temperature_deviation_C','chiller_usage_pct','ahu_usage_pct','cooling_action_label','cooling_action_id']:
    dd(col, 'Cooling/thermal feature from cold-source control dataset pattern', 'various', 'archive.zip::cold_source_control_dataset.csv tiled to 2019 timeline', 'thermal/cooling state')
for col in ['grid_load_MW','grid_load_forecast_MW','grid_solar_generation_MW','grid_wind_generation_MW','solar_profile_DE','price_market_EUR_per_MWh','price_market_EUR_per_kWh']:
    dd(col, 'German grid/market/renewable time series', 'various', 'time_series_60min_singleindex.csv / OPSD Germany 2019', 'grid context')
for col in ['source_load_file','source_grid_file','source_cooling_file','source_pv_method','source_carbon_method','source_dr_method','scenario_id']:
    dd(col, 'Provenance or scenario descriptor', 'text', 'Generated metadata', 'reproducibility')
# add remaining not defined
existing = {d['column'] for d in data_dictionary}
for col in df_out.columns:
    if col not in existing:
        dd(col, 'Derived or auxiliary benchmark variable', 'various', 'Generated during dataset construction', 'model feature or diagnostic')

dict_df = pd.DataFrame(data_dictionary)

# ------------------ quality summary ------------------
quality = []
for col in df_out.columns:
    s = df_out[col]
    quality.append({
        'column': col,
        'dtype': str(s.dtype),
        'missing_count': int(s.isna().sum()),
        'missing_fraction': float(s.isna().mean()),
        'min': float(s.min()) if pd.api.types.is_numeric_dtype(s) and s.notna().any() else None,
        'mean': float(s.mean()) if pd.api.types.is_numeric_dtype(s) and s.notna().any() else None,
        'max': float(s.max()) if pd.api.types.is_numeric_dtype(s) and s.notna().any() else None,
    })
quality_df = pd.DataFrame(quality)

# ------------------ source table ------------------
sources = pd.DataFrame([
    {
        'source_label':'NLR GenAI whole-facility inference load',
        'uploaded_file':'data.zip',
        'path_used':nlr_profile,
        'original_resolution':'1 minute',
        'original_time_span':'2018 full year',
        'used_for':'P_IT_kW, ai_utilization',
        'notes':'Shifted to 2019 calendar and resampled to 15 minutes.'
    },
    {
        'source_label':'Open Power System Data / European time-series singleindex',
        'uploaded_file':'time_series_60min_singleindex.csv',
        'path_used':'Germany columns for 2019',
        'original_resolution':'60 minutes',
        'original_time_span':'2014-12-31 to 2020-09-30; 2019 selected',
        'used_for':'German load, price, solar profile, wind/solar generation',
        'notes':'Hourly data interpolated/forward-filled to 15 minutes.'
    },
    {
        'source_label':'Cold-source/cooling-control dataset (user-provided Kaggle/archive dataset)',
        'uploaded_file':'archive.zip',
        'path_used':'cold_source_control_dataset.csv',
        'original_resolution':'hourly',
        'original_time_span':'2025-01-01 to 2025-05-26',
        'used_for':'Cooling/thermal patterns, cooling action labels, ambient/inlet/outlet temperatures',
        'notes':'Tiled cyclically over 2019 and scaled to NLR data-center power.'
    },
    {
        'source_label':'Global data-center static characteristics (user-provided Kaggle/archive dataset)',
        'uploaded_file':'archive (1).zip',
        'path_used':'Book1 (1).csv / Book1.xlsx',
        'original_resolution':'static table',
        'original_time_span':'not time-series',
        'used_for':'Background/context only; not used to generate row-level time series',
        'notes':'Useful for thesis introduction/site motivation.'
    },
    {
        'source_label':'Auxiliary mixed energy/weather/battery datasets',
        'uploaded_file':'dataset.zip',
        'path_used':'weatherHistory.csv, power_system_dispatch_drl.csv, gen_by_fuel_0.csv, Battery_Data_Cleaned.csv',
        'original_resolution':'mixed',
        'original_time_span':'mixed',
        'used_for':'Not directly merged in main dataset; can support later weather/battery degradation extensions',
        'notes':'Not time-aligned with NLR/OPSD; excluded from main row-level benchmark to avoid false synchronization.'
    },
    {
        'source_label':'Generated VPP service layer',
        'uploaded_file':'not applicable',
        'path_used':'algorithmic construction',
        'original_resolution':'15 minutes',
        'original_time_span':'2019',
        'used_for':'Pgrid_ref_kW, DR_active, DR_import_limit_kW, forecasts, carbon proxy',
        'notes':'Generated transparently and reproducibly from load/price/grid-stress rules.'
    },
])

# ------------------ Save files ------------------
main_csv = OUT/'data'/'green_dc_vpp_2019_15min.csv'
df_out.to_csv(main_csv, index=False)
# compressed copy
main_gz = OUT/'data'/'green_dc_vpp_2019_15min.csv.gz'
df_out.to_csv(main_gz, index=False, compression='gzip')
# sample first 7 days
df_out[df_out['timestamp_utc'] < '2019-01-08'].to_csv(OUT/'data'/'green_dc_vpp_sample_7days.csv', index=False)
# metadata tables
dict_df.to_csv(OUT/'docs'/'data_dictionary.csv', index=False)
quality_df.to_csv(OUT/'docs'/'data_quality_summary.csv', index=False)
sources.to_csv(OUT/'docs'/'source_provenance.csv', index=False)
with open(OUT/'docs'/'battery_and_system_assumptions.json','w') as f: json.dump({
    'battery': BATTERY,
    'pv_capacity_kWp': PV_CAPACITY_KWP,
    'other_auxiliary_load_fraction_of_IT': PUE_BASE_OTHER,
    'grid_import_contract_limit_kW': contract_limit,
    'dispatch_resolution_minutes': 15,
    'timestamp_alignment_note': 'Hybrid benchmark aligned to 2019. NLR 2018 load is shifted to 2019; cold-source 2025 cooling pattern is tiled; OPSD Germany 2019 is real calendar data.',
}, f, indent=2)

# description markdown
stats = {
    'rows': len(df_out),
    'start': str(df_out['timestamp_utc'].min()),
    'end': str(df_out['timestamp_utc'].max()),
    'mean_total_load_kW': df_out['P_total_dc_kW'].mean(),
    'max_total_load_kW': df_out['P_total_dc_kW'].max(),
    'mean_pv_kW': df_out['Ppv_kW'].mean(),
    'max_pv_kW': df_out['Ppv_kW'].max(),
    'mean_price_EUR_MWh': df_out['price_market_EUR_per_MWh'].mean(),
    'dr_intervals': int(df_out['DR_active'].sum()),
    'dr_hours': float(df_out['DR_active'].sum()*0.25),
    'contract_limit': contract_limit,
}
readme = f"""# Green Data Center VPP Benchmark Dataset (2019, 15-minute)

## Purpose

This package builds a research-ready benchmark for the thesis topic **Green Data Center based Virtual Power Plant Construction and Operation Methods using Reinforcement Learning**. It is designed for RL/Safe-SAC, rule-based, MPC, and ablation experiments involving data-center load, cooling flexibility, battery storage, local PV, German grid price/load signals, carbon-aware operation, and VPP demand-response events.

## Dataset status

This is a **hybrid real/simulated benchmark**, not a measured single-site VPP dataset. It combines real or dataset-provided time-series layers with transparent generated variables where public VPP dispatch data are unavailable.

## Main output

- `data/green_dc_vpp_2019_15min.csv` — full 2019 dataset at 15-minute resolution.
- `data/green_dc_vpp_2019_15min.csv.gz` — compressed copy.
- `data/green_dc_vpp_sample_7days.csv` — small sample for quick testing.
- `docs/data_dictionary.csv` — column definitions.
- `docs/source_provenance.csv` — source table.
- `docs/data_quality_summary.csv` — missingness/statistics summary.
- `docs/battery_and_system_assumptions.json` — battery/PV/system assumptions.
- `scripts/build_green_dc_vpp_dataset.py` — generation script copied for reproducibility.

## Basic statistics

| Item | Value |
|---|---:|
| Rows | {stats['rows']:,} |
| Resolution | 15 minutes |
| Start | {stats['start']} |
| End | {stats['end']} |
| Mean total data-center load | {stats['mean_total_load_kW']:.2f} kW |
| Max total data-center load | {stats['max_total_load_kW']:.2f} kW |
| Mean local PV | {stats['mean_pv_kW']:.2f} kW |
| Max local PV | {stats['max_pv_kW']:.2f} kW |
| Mean market price | {stats['mean_price_EUR_MWh']:.2f} EUR/MWh |
| DR intervals | {stats['dr_intervals']} intervals |
| DR duration | {stats['dr_hours']:.1f} hours |
| Grid import contract limit | {stats['contract_limit']:.2f} kW |

## Existing data used

1. **NLR GenAI whole-facility profile** from `data.zip`  
   Used file: `03_whole-facility_profiles/inference/simulated_data/inference_1MW_283nodes_40u_power.csv`.  
   Used for `P_IT_kW` and `ai_utilization` after 1-minute to 15-minute resampling.

2. **OPSD Germany grid/market data** from `time_series_60min_singleindex.csv`  
   Used Germany 2019 columns for grid load, load forecast, solar generation/profile, wind generation, and day-ahead price.  
   Used for `grid_load_MW`, `Ppv_kW`, `price_*`, renewable share, and carbon proxy.

3. **Cold-source control dataset** from `archive.zip`  
   Used file: `cold_source_control_dataset.csv`.  
   Used for cooling/thermal patterns: ambient temperature, inlet/outlet temperatures, cooling action labels, chiller/AHU usage, and modeled cooling ratio.

4. **Static data-center country table** from `archive (1).zip`  
   Used for background/context only, not row-level time-series construction.

5. **Auxiliary mixed dataset** from `dataset.zip`  
   Contains weather, mixed dispatch, generation-by-fuel, and NASA battery data. These are not directly merged into the row-level benchmark because their timestamps do not align with the main 2019 benchmark. They are recommended for later weather/COP and battery degradation model extensions.

## Built/generated variables

The following variables are generated because public measured VPP dispatch events are not included in the uploaded data:

- `P_cooling_kW`: modeled from NLR IT load and cold-source cooling/ambient patterns.
- `P_other_kW`: modeled as 5% of IT load.
- `Ppv_kW`: OPSD German solar profile scaled to a 1000 kWp local PV plant.
- `carbon_gCO2_per_kWh_proxy`: generated from German wind+solar share; this is a carbon proxy, not measured carbon intensity.
- `Pgrid_ref_kW`: generated VPP reference from trailing smoothed no-battery grid import and contract cap.
- `DR_active`: generated on high-price/high-grid-load days from 16:00 to 18:00 UTC.
- `DR_import_limit_kW`: generated feasible DR import limit based on baseline import and battery power capability.
- forecast columns: generated with bounded noise for RL/MPC observation testing.

## Recommended research focus

Use this dataset for the specific research area:

> Reinforcement-learning-based operation of a green data-center VPP with cooling flexibility, UPS/BESS battery storage, PV integration, carbon-aware grid import, and demand-response service participation.

This aligns with the proposal's need for integrated data-center energy modeling, RL task formulation, battery degradation awareness, carbon-aware decision-making, and standardized multi-objective metrics.

## Recommended model inputs

Minimum state vector:

```text
SOC, P_total_dc_kW, Pdc_forecast_kW, Ppv_kW, Ppv_forecast_kW,
price_buy_EUR_per_kWh, carbon_gCO2_per_kWh_proxy,
ambient_temp_C, inlet_temp_C, temperature_deviation_C,
Pgrid_ref_kW, DR_active, DR_import_limit_for_model_kW,
hour_of_day, day_of_week
```

Recommended actions:

```text
battery_power_kW, cooling_adjustment_or_mode
```

Initial version can use battery-only control while treating cooling as exogenous. The stronger thesis version should add cooling setpoint/mode adjustment.

## Limitations

- This is not a single measured physical VPP site.
- NLR load, OPSD grid data, and cold-source cooling data are aligned by construction.
- Carbon intensity is a proxy derived from renewable share, not a measured carbon feed.
- DR/VPP events are generated reproducibly, not actual market dispatch instructions.
- Battery degradation is not measured in this row-level dataset; use the supplied assumptions or later calibrate with `dataset.zip` NASA battery data.
"""
(OUT/'docs'/'DATASET_DESCRIPTION.md').write_text(readme, encoding='utf-8')
(OUT/'README.md').write_text(readme, encoding='utf-8')
# copy script into package
shutil.copy('/mnt/data/build_green_dc_vpp_dataset.py', OUT/'scripts'/'build_green_dc_vpp_dataset.py')

# ------------------ figures ------------------
# Week preview
week = df_out[(df_out['timestamp_utc']>='2019-01-07') & (df_out['timestamp_utc']<'2019-01-14')].copy()
fig, ax = plt.subplots(3,1,figsize=(14,8),sharex=True)
ax[0].plot(pd.to_datetime(week['timestamp_utc']), week['P_total_dc_kW'], label='Total data-center load')
ax[0].plot(pd.to_datetime(week['timestamp_utc']), week['P_IT_kW'], label='IT load', alpha=0.8)
ax[0].plot(pd.to_datetime(week['timestamp_utc']), week['Ppv_kW'], label='PV generation', alpha=0.8)
ax[0].set_ylabel('kW'); ax[0].legend(); ax[0].grid(True, alpha=.3)
ax[1].plot(pd.to_datetime(week['timestamp_utc']), week['price_market_EUR_per_MWh'], label='Day-ahead price')
ax[1].set_ylabel('EUR/MWh'); ax[1].grid(True, alpha=.3)
ax[2].plot(pd.to_datetime(week['timestamp_utc']), week['P_import_without_battery_kW'], label='No-battery import')
ax[2].plot(pd.to_datetime(week['timestamp_utc']), week['Pgrid_ref_kW'], label='VPP reference')
ax[2].fill_between(pd.to_datetime(week['timestamp_utc']), 0, week['P_import_without_battery_kW'].max(), where=week['DR_active'].astype(bool), alpha=.2, label='DR active')
ax[2].set_ylabel('kW'); ax[2].legend(); ax[2].grid(True, alpha=.3)
fig.suptitle('Green Data Center VPP Dataset Preview (one week)')
fig.tight_layout()
fig.savefig(OUT/'figures'/'dataset_preview_week.png', dpi=180)
plt.close(fig)

# duration curve
fig, ax = plt.subplots(figsize=(9,5))
vals = np.sort(df_out['P_import_without_battery_kW'].values)[::-1]
ax.plot(np.arange(len(vals))/len(vals)*100, vals)
ax.axhline(contract_limit, linestyle='--', label='Contract limit')
ax.set_xlabel('Exceedance percentage [%]'); ax.set_ylabel('No-battery grid import [kW]')
ax.set_title('Grid-import duration curve before VPP battery dispatch')
ax.grid(True, alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT/'figures'/'grid_import_duration_curve_no_battery.png', dpi=180); plt.close(fig)

# ------------------ zip package ------------------
zip_path = Path('/mnt/data/green_dc_vpp_research_dataset_v1.zip')
if zip_path.exists(): zip_path.unlink()
shutil.make_archive(str(zip_path).replace('.zip',''), 'zip', OUT)

print('Created:', zip_path)
print('Dataset rows:', len(df_out), 'columns:', len(df_out.columns))
print('Main CSV:', main_csv)
print('Stats:', json.dumps(stats, indent=2))
