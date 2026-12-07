import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import ceil, floor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import os
import warnings

warnings.filterwarnings('ignore')
st.set_page_config(page_title="Логистика экспорта в порт N", layout="wide")

DATA_DIR = 'hackathon_urgups'
FILE_SHIHTA = os.path.join(DATA_DIR, 'shihta_history.csv')
FILE_RAIL = os.path.join(DATA_DIR, 'rail_history.csv')
FILE_VESSEL = os.path.join(DATA_DIR, 'vessel_history.csv')

PROFILES = {
    'A': {'weight': 0.250, 'defect': 0.02, 'daily_pcs': 300, 'daily_tons': 75.0},
    'B': {'weight': 0.160, 'defect': 0.05, 'daily_pcs': 500, 'daily_tons': 80.0},
    'C': {'weight': 0.045, 'defect': 0.07, 'daily_pcs': 900, 'daily_tons': 40.5},
}

CAP_40, CAP_20, CAP_WAGON, CAP_TRUCK = 26.5, 21.7, 69.5, 33.5
TIME_SCHEME_1_BASE, TIME_SCHEME_2_BASE = 13.0, 16.5
SIGMA_SCHEME_1, SIGMA_SCHEME_2 = 0.5, 1.5

TARIFFS = {
    'load_truck': 450, 'load_wagon': 430,
    'unload_E': 520, 'unload_T': 480,
    'stuff_E_40': 9000, 'stuff_E_20': 5500,
    'stuff_T_40': 8000, 'stuff_T_20': 5000,
    'storage_E': 280, 'storage_T': 320,
    'truck_O_E_per_km': 78, 'min_truck_O_E': 15000,
    'auto_E_rail_per_km': 90, 'min_auto_E_rail': 12000,
    'auto_T_N_per_km': 85, 'min_auto_T_N': 15000,
    'train_40': 240000, 'train_20': 180000,
    'wagon_O_T': 450000,
    'port_trans_40': 37700, 'port_trans_20': 31000,
    'port_storage_teu': 1270, 'port_free_days': 12,
}

def make_features(months):
    months = np.array(months, dtype=float)
    return np.column_stack([months, np.sin(2 * np.pi * months / 6), np.cos(2 * np.pi * months / 6)])

def predict_series(df, target_col, train_months=range(1, 28), test_months=range(28, 37)):
    monthly = df.groupby('month')[target_col].mean().reset_index()
    train = monthly[monthly['month'].isin(train_months)]
    test = monthly[monthly['month'].isin(test_months)]
    model = LinearRegression().fit(make_features(train['month']), train[target_col].values)
    preds = model.predict(make_features(test['month']))
    y_test = test[target_col].values
    baseline = np.full_like(y_test, train[target_col].values.mean(), dtype=float)
    return {
        'mae_model': mean_absolute_error(y_test, preds),
        'mae_baseline': mean_absolute_error(y_test, baseline),
        'future': model.predict(make_features([37, 38]))
    }

@st.cache_data
def load_and_train():
    df_shihta = pd.read_csv(FILE_SHIHTA)
    df_rail = pd.read_csv(FILE_RAIL)
    df_vessel = pd.read_csv(FILE_VESSEL)
    df_shihta['day_dev'] = df_shihta['actual_day'] - df_shihta['planned_day']
    df_vessel = df_vessel.rename(columns={'departure_delay_days': 'delay_days'})
    return {
        'day': predict_series(df_shihta, 'day_dev'),
        'tons': predict_series(df_shihta, 'actual_tons'),
        'cont': predict_series(df_rail, 'container_days'),
        'wagon': predict_series(df_rail, 'wagon_days'),
        'delay': predict_series(df_vessel, 'delay_days'),
    }

try:
    forecasts = load_and_train()
except FileNotFoundError:
    st.error(f"Файлы не найдены в папке `{DATA_DIR}/`.")
    st.stop()

st.sidebar.header("⚙️ Параметры симуляции")
horizon = st.sidebar.slider("Горизонт планирования (суток)", 28, 90, 56, 7)
use_ml = st.sidebar.toggle("Использовать ML-прогноз (месяцы 37–38)", True)
export_share = st.sidebar.slider("Доля экспортной продукции (%)", 10, 60, 30, 5) / 100.0
shihta_ratio = st.sidebar.slider("Расходный коэффициент шихты", 1.00, 1.25, 1.08, 0.01)
nominal_len = st.sidebar.slider("Базовая длина кампании печи (сут)", 5, 15, 9, 1)
time_shift_1 = st.sidebar.slider("Сдвиг времени хода Схема 1 (сут)", -3.0, 5.0, 0.0, 0.5)
time_shift_2 = st.sidebar.slider("Сдвиг времени хода Схема 2 (сут)", -3.0, 5.0, 0.0, 0.5)
n_sim = st.sidebar.slider("Итераций Монте-Карло (оценка риска)", 100, 2000, 500, 100)

def build_supplies(use_forecast, horizon_days):
    planned_days = sorted(set(range(1, horizon_days + 1, 3)))
    if not use_forecast:
        return [{'day': d, 'tons': 190.0} for d in planned_days]
    dev = float(np.mean(forecasts['day']['future']))
    tons = float(np.mean(forecasts['tons']['future']))
    supplies = [{'day': max(1, ceil(d + dev)), 'tons': tons} for d in planned_days]
    supplies.sort(key=lambda x: x['day'])
    return supplies

def simulate_production(supplies, horizon_days, s_ratio, exp_share, nom_len):
    seq = ['A', 'B', 'C', 'A', 'B', 'C']
    stock, supply_idx, rows = 0.0, 0, []
    camp_idx, campaign, remaining, changeover_left = 0, seq[0], nom_len, 0.0
    for day in range(1, horizon_days + 1):
        while supply_idx < len(supplies) and supplies[supply_idx]['day'] == day:
            stock += supplies[supply_idx]['tons']
            supply_idx += 1
        production, export_pcs, export_tons = 0.0, 0, 0.0
        if changeover_left > 0:
            changeover_left -= 1.0
            current_label = 'changeover'
        else:
            current_label = campaign
            production = min(PROFILES[campaign]['daily_tons'], stock / s_ratio)
            if production > 0:
                stock -= production * s_ratio
                good_pcs = floor((production / PROFILES[campaign]['weight']) * (1 - PROFILES[campaign]['defect']))
                export_pcs = floor(good_pcs * exp_share)
                export_tons = export_pcs * PROFILES[campaign]['weight']
            remaining -= 1.0
            if remaining <= 0:
                need_next = PROFILES[seq[(camp_idx + 1) % len(seq)]]['daily_tons'] * s_ratio
                if stock > need_next * 3:
                    remaining += 1
                else:
                    camp_idx = (camp_idx + 1) % len(seq)
                    campaign = seq[camp_idx]
                    remaining = nom_len
                    changeover_left = 0.5
        rows.append({'day': day, 'stock': stock, 'campaign': current_label, 'production_tons': production, 'export_pcs': export_pcs, 'export_tons': export_tons})
    return pd.DataFrame(rows)

def pack_containers(profile_pcs):
    pcsA, pcsB, pcsC = profile_pcs.get('A', 0), profile_pcs.get('B', 0), profile_pcs.get('C', 0)
    wA, wB, wC = PROFILES['A']['weight'], PROFILES['B']['weight'], PROFILES['C']['weight']
    n40, n20 = 0, 0
    heavy_mass = pcsA * wA + pcsB * wB
    while heavy_mass > 0:
        take = min(heavy_mass, CAP_40)
        takeC = min(CAP_40 - take, pcsC * wC)
        if takeC > 0:
            pcsC -= ceil(takeC / wC)
        heavy_mass -= take
        n40 += 1
    rem_C = pcsC * wC
    while rem_C > 0:
        take20 = min(CAP_20, rem_C)
        if take20 >= 15.0 or rem_C <= CAP_20:
            rem_C -= take20
            n20 += 1
        else:
            rem_C -= min(CAP_40, rem_C)
            n40 += 1
    return n40, n20

def pack_wagons(profile_pcs):
    total_mass = sum(profile_pcs.get(p, 0) * PROFILES[p]['weight'] for p in ['A', 'B', 'C'])
    return ceil(total_mass / CAP_WAGON) if total_mass > 0 else 0

def schedule_shipments(df_prod, time_scheme, vessel_days, delay_pred=0.0, name='Схема'):
    cutoffs = [(d + delay_pred) - 1.0 for d in vessel_days]
    batches = df_prod[df_prod['export_tons'] > 0].copy()
    batches['rem_t'] = batches['export_tons']
    batches['rem_p'] = batches['export_pcs']
    rows = []
    for v_idx, cutoff in enumerate(cutoffs):
        tons_t, pcs_t, days_t = 0.0, 0, []
        for idx in batches.index:
            if batches.at[idx, 'rem_t'] <= 0:
                continue
            if batches.at[idx, 'day'] + time_scheme <= cutoff:
                tons_t += batches.at[idx, 'rem_t']
                pcs_t += int(batches.at[idx, 'rem_p'])
                days_t.append(int(batches.at[idx, 'day']))
                batches.at[idx, 'rem_t'] = 0.0
                batches.at[idx, 'rem_p'] = 0
        rows.append({'схема': name, 'судно_день': vessel_days[v_idx], 'отсечка': round(cutoff, 2), 'тонн': round(tons_t, 2), 'штук': pcs_t, 'партии_дни': str(days_t)})
    shipments = pd.DataFrame(rows)
    return shipments, shipments['тонн'].sum(), shipments['штук'].sum(), batches['rem_t'].sum()

def calc_costs(shipments, time_scheme, scheme_name, n40, n20, n_wagons, total_mass):
    if total_mass <= 0:
        return pd.DataFrame(columns=['Статья', 'Стоимость, ₽']), 0.0
    port_transport = n40 * TARIFFS['port_trans_40'] + n20 * TARIFFS['port_trans_20']
    port_storage = 0.0
    teu = n40 * 2 + n20
    for _, sh in shipments.iterrows():
        days_list = eval(sh['партии_дни'])
        if sh['тонн'] <= 0 or len(days_list) == 0:
            continue
        storage_days = max(0.0, sh['отсечка'] - (max(days_list) + time_scheme))
        billable = max(0.0, storage_days - TARIFFS['port_free_days'])
        port_storage += billable * TARIFFS['port_storage_teu'] * teu * (sh['тонн'] / total_mass)

    if scheme_name == 'Схема 1':
        items = [
            ('Погрузка в O (авто)', total_mass * TARIFFS['load_truck']),
            ('Авто O→E', ceil(total_mass / CAP_TRUCK) * max(680 * TARIFFS['truck_O_E_per_km'], TARIFFS['min_truck_O_E'])),
            ('Выгрузка E', total_mass * TARIFFS['unload_E']),
            ('Хранение E (1 сут)', total_mass * TARIFFS['storage_E']),
            ('Стаффировка E', n40 * TARIFFS['stuff_E_40'] + n20 * TARIFFS['stuff_E_20']),
            ('Авто E→жд', (n40 + n20) * max(25 * TARIFFS['auto_E_rail_per_km'], TARIFFS['min_auto_E_rail'])),
            ('ЖД контейнерный поезд', n40 * TARIFFS['train_40'] + n20 * TARIFFS['train_20']),
        ]
    else:
        items = [
            ('Погрузка в O (полувагон)', total_mass * TARIFFS['load_wagon']),
            ('ЖД O→T (полувагоны)', n_wagons * TARIFFS['wagon_O_T']),
            ('Выгрузка T', total_mass * TARIFFS['unload_T']),
            ('Хранение T (1 сут)', total_mass * TARIFFS['storage_T']),
            ('Стаффировка T', n40 * TARIFFS['stuff_T_40'] + n20 * TARIFFS['stuff_T_20']),
            ('Авто T→N', ceil(total_mass / CAP_TRUCK) * max(40 * TARIFFS['auto_T_N_per_km'], TARIFFS['min_auto_T_N'])),
        ]
    items.extend([('Порт: перевалка', port_transport), ('Порт: хранение (>12 сут)', port_storage)])
    df_items = pd.DataFrame(items, columns=['Статья', 'Стоимость, ₽'])
    total = df_items['Стоимость, ₽'].sum()
    df_items.loc[len(df_items)] = ['ИТОГО', total]
    return df_items, total

supplies = build_supplies(use_ml, horizon)
df_prod = simulate_production(supplies, horizon, shihta_ratio, export_share, nominal_len)
vessel_days = list(range(7, horizon + 1, 7))
t1 = (float(forecasts['cont']['future'].mean()) + 2.0 if use_ml else TIME_SCHEME_1_BASE) + time_shift_1
t2 = (float(forecasts['wagon']['future'].mean()) + 0.5 if use_ml else TIME_SCHEME_2_BASE) + time_shift_2
delay = float(forecasts['delay']['future'].mean()) if use_ml else 0.0

pcs_total = {p: int(df_prod[df_prod['campaign'] == p]['export_pcs'].sum()) for p in ['A', 'B', 'C']}
total_mass = sum(pcs_total[p] * PROFILES[p]['weight'] for p in pcs_total)

results = {}
for name, t_scheme in [('Схема 1', t1), ('Схема 2', t2)]:
    shipments, exp_tons, exp_pcs, rejected = schedule_shipments(df_prod, t_scheme, vessel_days, delay_pred=delay, name=name)
    n40, n20 = pack_containers(pcs_total)
    n_wagons = pack_wagons(pcs_total)
    ratio = exp_tons / total_mass if total_mass > 0 else 0
    n40_e, n20_e, n_w_e = int(round(n40 * ratio)), int(round(n20 * ratio)), int(round(n_wagons * ratio))
    items, total_cost = calc_costs(shipments, t_scheme, name, n40_e, n20_e, n_w_e, exp_tons)
    results[name] = {
        'shipments': shipments, 'export_tons': exp_tons, 'rejected_tons': rejected,
        'n40': n40_e, 'n20': n20_e, 'n_wagons': n_w_e,
        'items': items, 'total_cost': total_cost, 'time': t_scheme
    }

risk_rows = []
np.random.seed(42)
for name, r in results.items():
    sigma = SIGMA_SCHEME_1 if name == 'Схема 1' else SIGMA_SCHEME_2
    lost_tons, total_tons_sim = 0.0, 0.0
    for _ in range(n_sim):
        _, exp_t, _, _ = schedule_shipments(df_prod, r['time'] + np.random.normal(0, sigma), vessel_days, delay_pred=0.0, name=name)
        lost_tons += (df_prod['export_tons'].sum() - exp_t)
        total_tons_sim += df_prod['export_tons'].sum()
    prob_loss = (lost_tons / n_sim) / (total_tons_sim / n_sim) if total_tons_sim > 0 else 0
    exp_cost = r['total_cost'] / (1 - prob_loss) if prob_loss < 1 else float('inf')
    risk_rows.append({
        'Схема': name, 'Время хода (сут)': round(r['time'], 2),
        'Отгружено (т)': round(r['export_tons'], 1), 'Не успело (т)': round(r['rejected_tons'], 1),
        'Затраты (₽)': round(r['total_cost'], 0), 'Риск срыва (%)': round(prob_loss * 100, 1),
        'Ожидаемая стоимость (₽)': round(exp_cost, 0)
    })

risk_df = pd.DataFrame(risk_rows)
best_scheme = risk_df.sort_values('Ожидаемая стоимость (₽)').iloc[0]['Схема']

st.title("🚂 Логистика экспорта в порт N")
st.caption(f"Интерактивный симулятор цепей поставок • Рекомендуемый вариант: **{best_scheme}**")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Выпуск стали всего", f"{df_prod['production_tons'].sum():,.0f} т".replace(",", " "))
k2.metric("Экспортная продукция", f"{df_prod['export_tons'].sum():,.0f} т".replace(",", " "))
k3.metric("Затраты Схема 1", f"{results['Схема 1']['total_cost'] / 1e6:.2f} млн ₽", f"Отгружено: {results['Схема 1']['export_tons']:.0f} т")
k4.metric("Затраты Схема 2", f"{results['Схема 2']['total_cost'] / 1e6:.2f} млн ₽", f"Отгружено: {results['Схема 2']['export_tons']:.0f} т")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Графики и аналитика", "⚖️ Сравнение схем и риски", "🚢 План отгрузок по судам", "🏭 Производство и ML-прогноз"])

with tab1:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes[0, 0].plot(df_prod['day'], df_prod['stock'], label='Остаток шихты (т)', color='#1976D2', linewidth=2)
    ax2 = axes[0, 0].twinx()
    ax2.bar(df_prod['day'], df_prod['production_tons'], alpha=0.35, color='#43A047', label='Выпуск стали (т)')
    axes[0, 0].set_title('Динамика шихты и выпуска стали')
    axes[0, 0].legend(loc='upper left')
    ax2.legend(loc='upper right')

    axes[0, 1].bar(df_prod['day'], df_prod['export_tons'], color='#FB8C00')
    axes[0, 1].set_title('Посуточный выпуск экспортной продукции (т)')

    for name, r in results.items():
        df_it = r['items'][r['items']['Статья'] != 'ИТОГО']
        axes[1, 0].barh(df_it['Статья'] + f' [{name}]', df_it['Стоимость, ₽'] / 1e6, alpha=0.75)
    axes[1, 0].set_title('Структура затрат (млн ₽)')

    axes[1, 1].hist(np.random.normal(t1, SIGMA_SCHEME_1, 2000), bins=40, alpha=0.6, label=f'Схема 1 (μ={t1:.1f})', color='#1E88E5')
    axes[1, 1].hist(np.random.normal(t2, SIGMA_SCHEME_2, 2000), bins=40, alpha=0.6, label=f'Схема 2 (μ={t2:.1f})', color='#FB8C00')
    axes[1, 1].set_title('Распределение времени доставки (сут)')
    axes[1, 1].legend()

    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("Итоговое сравнение с учётом рисков (Монте-Карло)")
    st.dataframe(risk_df, use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Схема 1** (Контейнеры: {results['Схема 1']['n40']}×40', {results['Схема 1']['n20']}×20')")
        st.dataframe(results['Схема 1']['items'], use_container_width=True)
    with col_b:
        st.markdown(f"**Схема 2** (Полувагонов: {results['Схема 2']['n_wagons']} шт.)")
        st.dataframe(results['Схема 2']['items'], use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("График подхода к судам — Схема 1")
        st.dataframe(results['Схема 1']['shipments'], use_container_width=True)
    with c2:
        st.subheader("График подхода к судам — Схема 2")
        st.dataframe(results['Схема 2']['shipments'], use_container_width=True)

with tab4:
    st.subheader("Качество ML-модели (контроль на месяцах 28–36)")
    mae_table = pd.DataFrame([
        {'Показатель': 'Отклонение дня шихты', 'MAE модели': round(forecasts['day']['mae_model'], 3), 'MAE baseline': round(forecasts['day']['mae_baseline'], 3)},
        {'Показатель': 'Объём поставки шихты (т)', 'MAE модели': round(forecasts['tons']['mae_model'], 3), 'MAE baseline': round(forecasts['tons']['mae_baseline'], 3)},
        {'Показатель': 'Время хода контейнера (сут)', 'MAE модели': round(forecasts['cont']['mae_model'], 3), 'MAE baseline': round(forecasts['cont']['mae_baseline'], 3)},
        {'Показатель': 'Время хода полувагона (сут)', 'MAE модели': round(forecasts['wagon']['mae_model'], 3), 'MAE baseline': round(forecasts['wagon']['mae_baseline'], 3)},
        {'Показатель': 'Задержка судна (сут)', 'MAE модели': round(forecasts['delay']['mae_model'], 3), 'MAE baseline': round(forecasts['delay']['mae_baseline'], 3)},
    ])
    st.dataframe(mae_table, use_container_width=True)
    st.subheader("Посуточный журнал производства")
    st.dataframe(df_prod, use_container_width=True)

