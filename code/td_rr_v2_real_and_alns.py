#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD-TSP v2 — Keşifsel Ek Deneyler S9 ve S10 (Ön-Kayıt Sonrası / Exploratory — Aşama 1 Güncellemesi):
  S9: Gerçek Kentsel Saatlik Trafik Hız Verilerinde (İBB İstanbul Açık Veri Portalı
      Avrupa Yakası N=450 Sensör Bölgesi ve METR-LA Los Angeles PeMS N=207 Sensör Ağı)
      Mekânsal Faz Kaymasının Ampirik Ölçümü ve Doğrudan 24-Saatlik Parçalı-Sabit IGP
      Hız Profilleri (Sinüs Yaklaşıklığı Olmadan) Üzerinde Gerçek-Asenkron vs.
      Gerçek-Senkron (Sıfır-Fazlı Kontrol) TD-TSP Analizi (n in {16, 100, 200, 350}).
  S10: Güncel Literatür Metasezgiseli ALNS-TD (Ropke & Pisinger, 2006 adaptif rulet
       ağırlık güncellemesi + Christiaens & Vanden Berghe, 2020 SISR String Removal +
       Shaw/Radyal + Worst-Delay + Rastgele yıkım bankası + Regret-2 Saat-Duyarlı Onarım)
       Ayrı Hiperparametre Kalibrasyonu, 10 Büyük Harita (442 <= n <= 1323) Kıyaslaması
       ve 60 Saniyelik Yakınsama (Convergence / Anytime) Profili.

Not: Ana çözücü td_rr_v2.py (SHA-256: 085B1776FBC6490F442EE22D5C0FE7DD1881ED5047E028CBEA053CFEF1970EC2)
ve PREREGISTRATION_v2_frozen.md hiçbir biçimde değiştirilmemiştir.
"""

import io
import math
import os
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats

import td_rr_v2 as core
import td_rr_v2_supp as supp

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "instances" / "real_traffic"


# =====================================================================
# 1. GERÇEK KENTSEL 24-SAATLİK HIZ VERİLERİNİN İNDİRİLMESİ VE FAZ ANALİZİ (S9)
# =====================================================================

def fetch_and_prepare_real_traffic():
    """
    İki gerçek kentsel trafik veri setini indirir ve 24 saatlik (Z=24) hafta içi
    ampirik hız profillerini çıkarır:
      1) İBB İstanbul Açık Veri Portalı (Ocak 2020 saatlik Geohash hız verisi,
         Boğaz/deniz geçişi yapaylığını önlemek üzere Avrupa Yakası lon < 28.995,
         24 saat kesintisiz aktif en yüksek hacimli N=450 sensör bölgesi)
      2) METR-LA Los Angeles County (N=207 PeMS loop dedektörü, Mart 2012 5-dk hız verisi)
    """
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    ibb_cache = REAL_DIR / "ibb_istanbul_sensors_24h.csv"
    metr_cache = REAL_DIR / "metr_la_sensors_24h.csv"
    phase_csv = BASE_DIR / "results_supp_real_phase_stats.csv"

    ctx = ssl._create_unverified_context()

    # --- A) İBB İSTANBUL AVRUPA YAKASI 24-SAAT TRAFİK HIZ VERİSİ (N=450) ---
    need_ibb = True
    if ibb_cache.exists():
        try:
            df_chk = pd.read_csv(ibb_cache)
            if len(df_chk) >= 400 and df_chk["lon"].max() < 29.00:
                need_ibb = False
        except Exception:
            need_ibb = True

    if need_ibb:
        print("[S9] İBB İstanbul Avrupa Yakası (N=450) 24-saatlik trafik hız verisi hazırlanıyor...")
        u_ibb = (
            "https://data.ibb.gov.tr/dataset/3ee6d744-5da2-40c8-9cd6-0e3e41f1928f/"
            "resource/db9c7fb3-e7f9-435a-92f4-1b917e357821/download/traffic_density_202001.csv"
        )
        req = urllib.request.Request(
            u_ibb, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-25000000"}
        )
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
            raw = r.read().decode("utf-8", errors="ignore")
        lines = raw.splitlines()[:-1]
        df_raw = pd.read_csv(io.StringIO("\n".join(lines)))
        df_raw["dt"] = pd.to_datetime(df_raw["DATE_TIME"], errors="coerce")
        df_raw = df_raw.dropna(
            subset=["dt", "LATITUDE", "LONGITUDE", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"]
        )
        # Hafta içi günler ve yalnızca Avrupa Yakası (Boğaz su geçişi olmadan tek kara parçası)
        df_wk = df_raw[
            (df_raw["dt"].dt.day != 1)
            & (df_raw["dt"].dt.dayofweek < 5)
            & (df_raw["LONGITUDE"] < 28.995)
            & (df_raw["LATITUDE"] < 41.20)
        ].copy()
        df_wk["hour"] = df_wk["dt"].dt.hour

        gh_stats = (
            df_wk.groupby("GEOHASH")
            .agg(
                lat=("LATITUDE", "first"),
                lon=("LONGITUDE", "first"),
                total_veh=("NUMBER_OF_VEHICLES", "sum"),
                n_hours=("hour", "nunique"),
                mean_spd=("AVERAGE_SPEED", "mean"),
            )
            .reset_index()
        )
        gh_valid = gh_stats[(gh_stats["n_hours"] == 24) & (gh_stats["mean_spd"] >= 15.0)].copy()
        gh_valid = gh_valid.sort_values("total_veh", ascending=False).head(450).reset_index(drop=True)

        piv = (
            df_wk[df_wk["GEOHASH"].isin(set(gh_valid["GEOHASH"]))]
            .pivot_table(index="GEOHASH", columns="hour", values="AVERAGE_SPEED", aggfunc="mean")
            .reindex(gh_valid["GEOHASH"])
        )
        piv = piv.interpolate(axis=1).bfill(axis=1).ffill(axis=1)

        rows = []
        lat0 = gh_valid["lat"].mean()
        lon0 = gh_valid["lon"].mean()
        cos_lat = math.cos(math.radians(lat0))
        for _, r in gh_valid.iterrows():
            gh = r["GEOHASH"]
            spds = np.clip(piv.loc[gh, list(range(24))].values.astype(float), 5.0, 130.0)
            xm = (r["lon"] - lon0) * 111320.0 * cos_lat
            ym = (r["lat"] - lat0) * 110540.0
            row_dict = {
                "sensor_id": gh,
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "x_m": float(xm),
                "y_m": float(ym),
                "total_veh": float(r["total_veh"]),
            }
            for h in range(24):
                row_dict[f"v_{h:02d}"] = round(float(spds[h]), 3)
            rows.append(row_dict)
        pd.DataFrame(rows).to_csv(ibb_cache, index=False)
        print(f"[S9] İBB İstanbul Avrupa Yakası 24-saat hız profili kaydedildi: {ibb_cache} (N={len(rows)})")

    # --- B) METR-LA LOS ANGELES PeMS SENSÖR AĞI ---
    if not metr_cache.exists():
        print("[S9] METR-LA Los Angeles PeMS sensör hız verisi indiriliyor...")
        u_loc = (
            "https://raw.githubusercontent.com/TrafficGCN/"
            "haversine_mapping_for_spatial_integration_in_graph_convolutional_networks/"
            "main/data/metr-la/sensors/metr_la_sensors_traffic.csv"
        )
        u_spd = (
            "https://raw.githubusercontent.com/TrafficGCN/"
            "haversine_mapping_for_spatial_integration_in_graph_convolutional_networks/"
            "main/data/metr-la/traffic/speed.csv"
        )
        req_loc = urllib.request.Request(u_loc, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_loc, timeout=30) as r:
            df_loc = pd.read_csv(io.StringIO(r.read().decode("utf-8")))

        req_spd = urllib.request.Request(
            u_spd, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-12000000"}
        )
        with urllib.request.urlopen(req_spd, timeout=45) as r:
            raw_spd = r.read().decode("utf-8", errors="ignore")
        spd_lines = raw_spd.splitlines()[:-1]
        df_spd = pd.read_csv(io.StringIO("\n".join(spd_lines)))
        df_spd["dt"] = pd.to_datetime(df_spd["DATETIMESTAMP"], errors="coerce")
        df_spd = df_spd.dropna(subset=["dt"])
        df_spd = df_spd[df_spd["dt"].dt.dayofweek < 5].copy()
        df_spd["hour"] = df_spd["dt"].dt.hour

        lat0 = df_loc["lat"].mean()
        lon0 = df_loc["long"].mean()
        cos_lat = math.cos(math.radians(lat0))

        rows = []
        for _, r in df_loc.iterrows():
            sid = str(int(r["detid"]))
            if sid not in df_spd.columns:
                continue
            s_series = pd.to_numeric(df_spd[sid], errors="coerce")
            s_series = s_series.where(s_series > 3.0, np.nan)
            hourly = s_series.groupby(df_spd["hour"]).mean().reindex(range(24))
            if hourly.isna().sum() > 4:
                continue
            spds = np.clip(hourly.interpolate().bfill().ffill().values.astype(float), 5.0, 85.0)
            xm = (float(r["long"]) - lon0) * 111320.0 * cos_lat
            ym = (float(r["lat"]) - lat0) * 110540.0
            row_dict = {
                "sensor_id": sid,
                "lat": float(r["lat"]),
                "lon": float(r["long"]),
                "x_m": float(xm),
                "y_m": float(ym),
                "total_veh": 1.0,
            }
            for h in range(24):
                row_dict[f"v_{h:02d}"] = round(float(spds[h]), 3)
            rows.append(row_dict)
        pd.DataFrame(rows).to_csv(metr_cache, index=False)
        print(f"[S9] METR-LA 24-saat hız profili kaydedildi: {metr_cache} (N={len(rows)})")

    df_ibb = pd.read_csv(ibb_cache)
    df_metr = pd.read_csv(metr_cache)

    phase_rows = []
    for city_code, city_label, df_city in [
        ("IBB_Istanbul", f"İBB İstanbul Avrupa Yakası (N={len(df_ibb)} Geohash Hücresi, Ocak 2020)", df_ibb),
        ("METR_LA", f"METR-LA Los Angeles (N={len(df_metr)} PeMS Sensörü, Mart 2012)", df_metr),
    ]:
        v_cols = [f"v_{h:02d}" for h in range(24)]
        V = df_city[v_cols].values.astype(float)
        N = V.shape[0]

        h_min_day = (6 + np.argmin(V[:, 6:23], axis=1)).astype(float)
        v_free = np.percentile(V, 90, axis=1, keepdims=True)
        delay_mult = np.maximum(1.0, v_free / np.maximum(V, 5.0)) - 1.0
        hours = np.arange(24, dtype=float)
        ang1 = 2.0 * np.pi * hours / 24.0
        w_day = np.maximum(delay_mult[:, 6:23], 1e-6)
        h_day_grid = np.arange(6, 23, dtype=float)
        cog_hour = np.sum(w_day * h_day_grid[None, :], axis=1) / np.sum(w_day, axis=1)

        c1 = np.sum(delay_mult * np.cos(ang1)[None, :], axis=1)
        s1 = np.sum(delay_mult * np.sin(ang1)[None, :], axis=1)
        phi1_hr = (np.arctan2(s1, c1) % (2.0 * np.pi)) * (24.0 / (2.0 * np.pi))

        v_max = np.max(V, axis=1)
        v_min = np.min(V, axis=1)
        v_mean = np.mean(V, axis=1)
        amp_u = (v_max - v_min) / np.maximum(v_mean, 1.0)
        slowdown_ratio = v_max / np.maximum(v_min, 1.0)

        pct_morning = float(np.mean((h_min_day >= 6) & (h_min_day < 11)) * 100.0)
        pct_midday = float(np.mean((h_min_day >= 11) & (h_min_day < 15)) * 100.0)
        pct_evening = float(np.mean(h_min_day >= 15) * 100.0)

        iqr_hmin = float(np.percentile(h_min_day, 75) - np.percentile(h_min_day, 25))
        span90_10_hmin = float(np.percentile(h_min_day, 90) - np.percentile(h_min_day, 10))
        std_hmin = float(np.std(h_min_day, ddof=1))
        span90_10_cog = float(np.percentile(cog_hour, 90) - np.percentile(cog_hour, 10))
        std_cog = float(np.std(cog_hour, ddof=1))

        diff_mat = np.abs(h_min_day[:, None] - h_min_day[None, :])
        mean_pair_diff_hr = float(np.mean(diff_mat[np.triu_indices(N, k=1)]))

        x = df_city["x_m"].values
        y = df_city["y_m"].values
        r_dist = np.sqrt(x ** 2 + y ** 2)
        X_reg = np.column_stack([np.ones(N), x / 1000.0, y / 1000.0, r_dist / 1000.0])
        beta_cog, _, _, _ = np.linalg.lstsq(X_reg, cog_hour, rcond=None)
        pred_cog = X_reg @ beta_cog
        r_spatial_cog, p_spatial_cog = stats.pearsonr(pred_cog, cog_hour)
        r_rad_amp, p_rad_amp = stats.spearmanr(r_dist, amp_u)

        df_city["h_min_day"] = h_min_day
        df_city["cog_hour"] = np.round(cog_hour, 3)
        df_city["phi1_hr"] = np.round(phi1_hr, 3)
        df_city["amp_u"] = np.round(amp_u, 3)
        df_city["slowdown_ratio"] = np.round(slowdown_ratio, 3)

        phase_rows.append({
            "city_code": city_code,
            "city_label": city_label,
            "n_sensors": N,
            "pct_peak_morning_06_11": round(pct_morning, 1),
            "pct_peak_midday_11_15": round(pct_midday, 1),
            "pct_peak_evening_15_22": round(pct_evening, 1),
            "hmin_p10": round(float(np.percentile(h_min_day, 10)), 2),
            "hmin_median": round(float(np.median(h_min_day)), 2),
            "hmin_p90": round(float(np.percentile(h_min_day, 90)), 2),
            "hmin_span90_10_hr": round(span90_10_hmin, 2),
            "hmin_iqr_hr": round(iqr_hmin, 2),
            "hmin_std_hr": round(std_hmin, 2),
            "mean_pairwise_peak_diff_hr": round(mean_pair_diff_hr, 2),
            "cog_span90_10_hr": round(span90_10_cog, 2),
            "cog_std_hr": round(std_cog, 2),
            "spatial_gradient_r": round(float(r_spatial_cog), 3),
            "spatial_gradient_p": float(p_spatial_cog),
            "radial_amp_spearman_r": round(float(r_rad_amp), 3),
            "radial_amp_spearman_p": float(p_rad_amp),
            "mean_slowdown_max_min": round(float(np.mean(slowdown_ratio)), 2),
            "p90_slowdown_max_min": round(float(np.percentile(slowdown_ratio, 90)), 2),
        })

    df_ibb.to_csv(ibb_cache, index=False)
    df_metr.to_csv(metr_cache, index=False)
    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(phase_csv, index=False)
    print("[S9] Ampirik faz kayması özet tablosu kaydedildi:", phase_csv)
    print(df_phase.to_string(index=False))
    return df_ibb, df_metr, df_phase


# =====================================================================
# 2. DOĞRUDAN 24-SAATLİK PARÇALI-SABİT GERÇEK IGP HIZ MOTORU (S9 — SİNÜS YOK)
# =====================================================================

@njit(nogil=True, cache=False)
def real24_edge_tt(u, v, t0, D, S24, L_slice):
    """
    Doğrudan 16-saatlik gündüz operasyon penceresi (06:00-22:00, Z=16 gerçek saatlik dilim)
    parçalı-sabit ampirik hız matrisi S24[n, 16] üzerinde Ichoua vd. (2003) sürekli
    dilim-geçişli seyahat süresi integrasyonu.
      - S24[u, k]: Sensör u'nun k in {0..15} gündüz saat dilimindeki (06:00..21:00)
        gerçek ölçülen normalize hızı s_u(k) in (0, 1].
      - Kenar (u, v) hızı: spd(k) = 0.5 * (S24[u, k] + S24[v, k]) in (0, 1].
      - Her dilimde spd(k) > 0 olduğundan katı FIFO özelliği teorem olarak geçerlidir.
    """
    rem = D[u, v]
    if rem <= 1e-12:
        return 0.0
    nz = S24.shape[1]
    inv_L = 1.0 / L_slice
    k = int(math.floor(t0 * inv_L))
    if k < 0:
        k = 0
    t = t0
    t_end = (k + 1) * L_slice
    for _ in range(96):
        idx = k % nz
        spd = 0.5 * (S24[u, idx] + S24[v, idx])
        dt_avail = t_end - t
        dist_can = spd * dt_avail
        if dist_can >= rem - 1e-12:
            return (t + rem / spd) - t0
        rem -= dist_can
        t = t_end
        k += 1
        t_end += L_slice
    return (t + rem) - t0


@njit(nogil=True, cache=False)
def real24_tour_cost(tour, D, S24, L_slice):
    n = tour.shape[0]
    t = 0.0
    for i in range(n):
        u = tour[i]
        v = tour[i + 1] if i + 1 < n else tour[0]
        t += real24_edge_tt(u, v, t, D, S24, L_slice)
    return t


@njit(nogil=True, cache=False)
def real24_td_nn_tour(D, S24, L_slice):
    n = D.shape[0]
    tour = np.empty(n, dtype=np.int64)
    vis = np.zeros(n, dtype=np.uint8)
    u = 0
    tour[0] = 0
    vis[0] = 1
    t = 0.0
    for step in range(1, n):
        best_v = -1
        best_dt = 1e30
        for v in range(1, n):
            if vis[v] == 0:
                dt = real24_edge_tt(u, v, t, D, S24, L_slice)
                if dt < best_dt:
                    best_dt = dt
                    best_v = v
        tour[step] = best_v
        vis[best_v] = 1
        t += best_dt
        u = best_v
    return tour


@njit(nogil=True, cache=False)
def real24_held_karp_exact(D, S24, L_slice):
    """FIFO altında doğrudan 24-saatlik ampirik IGP hız modeli için kesin global TD-TSP optimumu."""
    n = D.shape[0]
    m = n - 1
    num_masks = 1 << m
    INF = 1e300
    dp = np.full((num_masks, m), INF, dtype=np.float64)
    for i in range(m):
        dp[1 << i, i] = real24_edge_tt(0, i + 1, 0.0, D, S24, L_slice)
    full = num_masks - 1
    for mask in range(1, full):
        for i in range(m):
            if not (mask & (1 << i)):
                continue
            t0 = dp[mask, i]
            if t0 >= INF * 0.5:
                continue
            u = i + 1
            rem = full ^ mask
            while rem > 0:
                lsb = rem & -rem
                j = 0
                tmp = lsb
                while tmp > 1:
                    tmp >>= 1
                    j += 1
                t1 = t0 + real24_edge_tt(u, j + 1, t0, D, S24, L_slice)
                nm = mask | lsb
                if t1 < dp[nm, j]:
                    dp[nm, j] = t1
                rem ^= lsb
    best = INF
    for i in range(m):
        t0 = dp[full, i]
        if t0 < INF * 0.5:
            tot = t0 + real24_edge_tt(i + 1, 0, t0, D, S24, L_slice)
            if tot < best:
                best = tot
    return best


@njit(nogil=True, cache=False)
def real24_tension_and_arr(cn, cp, D, S24, L_slice, cand_list):
    n = D.shape[0]
    arr_t = np.zeros(n, dtype=np.float64)
    dt_edge = np.zeros(n, dtype=np.float64)
    tau = np.zeros(n, dtype=np.float64)
    u = 0
    t_cur = 0.0
    for _ in range(n):
        v = cn[u]
        arr_t[u] = t_cur
        dt = real24_edge_tt(u, v, t_cur, D, S24, L_slice)
        dt_edge[u] = dt
        t_cur += dt
        u = v
    for u in range(n):
        p = cp[u]
        s = cn[u]
        dt_direct = real24_edge_tt(p, s, arr_t[p], D, S24, L_slice)
        detour = (dt_edge[p] + dt_edge[u]) - dt_direct
        if detour < 0.0:
            detour = 0.0
        loc = 0.5 * (D[u, cand_list[u, 0]] + D[u, cand_list[u, 1]]) + 1.0
        tau[u] = (detour + 0.25 * (dt_edge[p] + dt_edge[u])) / loc
    return t_cur, arr_t, tau, dt_edge


@njit(nogil=True, cache=False)
def real24_solve_rr(D, S24, L_slice, cand_list, rad_list, time_limit, seed, mmax, dev0, ruin_mode, td_recreate):
    """
    3x2 R&R çözücüsünün (td_rr_v2.py solve_rr ile birebir aynı operatör ve
    kabul kurallarıyla) doğrudan 24-saatlik gerçek IGP hız matrisi S24 üzerindeki uygulaması.
    """
    np.random.seed(seed)
    t_start = core.now()
    deadline = t_start + time_limit
    n = D.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]

    cur = real24_td_nn_tour(D, S24, L_slice)
    cn = np.empty(n, dtype=np.int64)
    cp = np.empty(n, dtype=np.int64)
    wn = np.empty(n, dtype=np.int64)
    wp = np.empty(n, dtype=np.int64)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    edge_seen = np.zeros(n, dtype=np.int64)
    rem = np.zeros(mmax + 2, dtype=np.int64)
    cand_tour = np.zeros(n, dtype=np.int64)

    for i in range(n):
        u = cur[i]
        cn[u] = cur[(i + 1) % n]
        cp[u] = cur[(i - 1) % n]

    cur_len, arr_t, tau, dt_edge = real24_tension_and_arr(cn, cp, D, S24, L_slice, cand_list)
    best_len = cur_len
    best_tour = cur.copy()

    dev = dev0
    it = 0
    stamp = 0
    max_m = min(mmax, max(3, n // 3))

    while True:
        it += 1
        if (it & 63) == 0:
            t_now = core.now()
            if t_now >= deadline:
                break
            prog = min(1.0, (t_now - t_start) / time_limit)
            dev = dev0 * (1.0 - prog)

        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr_t[i]
            w_dt[i] = dt_edge[i]

        m = np.random.randint(2, max_m + 1)

        if ruin_mode == 1:
            c0 = np.random.randint(0, n)
            removed[c0] = 1
            rem[0] = c0
            cnt = 1
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1
        else:
            if np.random.rand() < 0.08:
                c0 = np.random.randint(0, n)
            else:
                best_u = np.random.randint(0, n)
                best_w = tau[best_u]
                for _ in range(11):
                    u_try = np.random.randint(0, n)
                    if tau[u_try] > best_w:
                        best_w = tau[u_try]
                        best_u = u_try
                c0 = best_u
            removed[c0] = 1
            rem[0] = c0
            cnt = 1
            if m >= 4 and np.random.rand() < 0.25:
                for nb in (cn[c0], cp[c0]):
                    if cnt < m and removed[nb] == 0:
                        removed[nb] = 1
                        rem[cnt] = nb
                        cnt += 1
            core_lim = (2 * m) // 3
            w_thr = 0.50 * tau[c0]
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    if cnt < core_lim or tau[v] >= w_thr or np.random.rand() < 0.50:
                        removed[v] = 1
                        rem[cnt] = v
                        cnt += 1
            while cnt < m:
                v = np.random.randint(0, n)
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1

        old_p0 = cp[c0]
        old_s0 = cn[c0]
        forbid_c0_old = np.random.rand() < 0.50

        for r in range(cnt):
            u = rem[r]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            if td_recreate:
                w_dt[p] = real24_edge_tt(p, s, w_arr[p], D, S24, L_slice)

        for r in range(cnt - 1, 0, -1):
            q = np.random.randint(0, r + 1)
            rem[r], rem[q] = rem[q], rem[r]

        for r in range(cnt):
            c = rem[r]
            best_d = 1e30
            ba, bb = -1, -1
            best_tc = 0.0
            best_dt_ac = 0.0
            best_dt_cb = 0.0
            stamp += 1
            for j in range(K):
                v = cand_list[c, j]
                if removed[v] == 1:
                    continue
                p = wp[v]
                if edge_seen[p] != stamp:
                    edge_seen[p] = stamp
                    if not (forbid_c0_old and c == c0 and p == old_p0 and v == old_s0):
                        if not td_recreate:
                            dl = D[p, c] + D[c, v] - D[p, v]
                            if dl < best_d:
                                best_d = dl
                                ba, bb = p, v
                        else:
                            raw_dl = (D[p, c] + D[c, v]) - w_dt[p]
                            if raw_dl < best_d:
                                tp = w_arr[p]
                                dt_pc = real24_edge_tt(p, c, tp, D, S24, L_slice)
                                tc = tp + dt_pc
                                dt_cv = real24_edge_tt(c, v, tc, D, S24, L_slice)
                                dl = dt_pc + dt_cv - w_dt[p]
                                if dl < best_d:
                                    best_d = dl
                                    ba, bb = p, v
                                    best_tc = tc
                                    best_dt_ac = dt_pc
                                    best_dt_cb = dt_cv
                if edge_seen[v] != stamp:
                    edge_seen[v] = stamp
                    s = wn[v]
                    if not (forbid_c0_old and c == c0 and v == old_p0 and s == old_s0):
                        if not td_recreate:
                            dl = D[v, c] + D[c, s] - D[v, s]
                            if dl < best_d:
                                best_d = dl
                                ba, bb = v, s
                        else:
                            raw_dl = (D[v, c] + D[c, s]) - w_dt[v]
                            if raw_dl < best_d:
                                tv = w_arr[v]
                                dt_vc = real24_edge_tt(v, c, tv, D, S24, L_slice)
                                tc2 = tv + dt_vc
                                dt_cs = real24_edge_tt(c, s, tc2, D, S24, L_slice)
                                dl = dt_vc + dt_cs - w_dt[v]
                                if dl < best_d:
                                    best_d = dl
                                    ba, bb = v, s
                                    best_tc = tc2
                                    best_dt_ac = dt_vc
                                    best_dt_cb = dt_cs
            if ba < 0:
                bv, bdist = -1, 1e30
                for v in range(n):
                    if removed[v] == 0 and D[c, v] < bdist:
                        bdist = D[c, v]
                        bv = v
                ba, bb = wp[bv], bv
                if td_recreate:
                    best_dt_ac = real24_edge_tt(ba, c, w_arr[ba], D, S24, L_slice)
                    best_tc = w_arr[ba] + best_dt_ac
                    best_dt_cb = real24_edge_tt(c, bb, best_tc, D, S24, L_slice)
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            if td_recreate:
                w_arr[c] = best_tc
                w_dt[ba] = best_dt_ac
                w_dt[c] = best_dt_cb
            removed[c] = 0

        u = 0
        for i in range(n):
            cand_tour[i] = u
            u = wn[u]
        f = real24_tour_cost(cand_tour, D, S24, L_slice)
        if f <= best_len * (1.0 + dev):
            cur_len = f
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            _, arr_t, tau, dt_edge = real24_tension_and_arr(cn, cp, D, S24, L_slice, cand_list)
            if f < best_len - 1e-9:
                best_len = f
                best_tour = cand_tour.copy()

    return best_len, it, best_tour


@njit(nogil=True, cache=False)
def real24_compute_arr_from(tour, arr, start, D, S24, L_slice):
    n = tour.shape[0]
    t = arr[start]
    for k in range(start, n):
        u = tour[k]
        v = tour[k + 1] if k + 1 < n else tour[0]
        t += real24_edge_tt(u, v, t, D, S24, L_slice)
        arr[k + 1] = t


@njit(nogil=True, cache=False)
def real24_run_ils_td_plus(D, S24, L_slice, cand_list, time_limit, seed):
    """Doğrudan 24-saatlik gerçek IGP hız matrisi S24 üzerinde FIFO-budanmış ILS-TD+."""
    np.random.seed(seed)
    deadline = core.now() + time_limit
    n = D.shape[0]
    KL = min(core.K_LS, cand_list.shape[1])
    arr = np.zeros(n + 1, dtype=np.float64)
    best_arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    dlb = np.zeros(n, dtype=np.uint8)
    buf = np.empty(4, dtype=np.int64)

    best = real24_td_nn_tour(D, S24, L_slice)
    for k in range(n):
        pos[best[k]] = k
    real24_compute_arr_from(best, arr, 0, D, S24, L_slice)

    cand = best.copy()
    while core.now() < deadline:
        improved = True
        ev = 0
        while improved:
            improved = False
            for i in range(n):
                u_node = cand[i]
                if dlb[u_node] == 1:
                    continue
                found_i = False
                for jj in range(KL):
                    c = cand_list[u_node, jj]
                    p = pos[c]
                    if p > i + 1:
                        lo, hi = i, p
                    elif p < i - 1:
                        lo, hi = p, i
                    else:
                        continue
                    ev += 1
                    if (ev & 127) == 0 and core.now() >= deadline:
                        break
                    limit = arr[hi + 1] - 1e-7
                    t = arr[lo]
                    prev = cand[lo]
                    for k in range(hi, lo, -1):
                        t += real24_edge_tt(prev, cand[k], t, D, S24, L_slice)
                        if t >= limit:
                            break
                        prev = cand[k]
                    if t < limit:
                        nxt = cand[hi + 1] if hi + 1 < n else cand[0]
                        t += real24_edge_tt(prev, nxt, t, D, S24, L_slice)
                    if t < limit:
                        core._reverse(cand, lo + 1, hi)
                        for k in range(lo + 1, hi + 1):
                            pos[cand[k]] = k
                            dlb[cand[k]] = 0
                        real24_compute_arr_from(cand, arr, lo, D, S24, L_slice)
                        improved = True
                        found_i = True
                        break
                if not found_i:
                    dlb[u_node] = 1
            if core.now() >= deadline:
                break
        if arr[n] < best_arr[n] - 1e-9 or best_arr[n] == 0.0:
            best = cand.copy()
            best_arr[:] = arr[:]
        if core.now() >= deadline:
            break
        # Yerel double-bridge kick
        if n > 12:
            span = min(n - 2, 80)
            base = np.random.randint(1, n - span)
            w = max(2, span // 4)
            a = base + np.random.randint(0, w)
            b = a + 1 + np.random.randint(0, w)
            c_idx = b + 1 + np.random.randint(0, w)
            d = min(n - 1, c_idx + 1 + np.random.randint(0, w))
            out = np.empty(n, dtype=np.int64)
            idx = 0
            for k in range(0, a):
                out[idx] = best[k]; idx += 1
            for k in range(c_idx, d):
                out[idx] = best[k]; idx += 1
            for k in range(b, c_idx):
                out[idx] = best[k]; idx += 1
            for k in range(a, b):
                out[idx] = best[k]; idx += 1
            for k in range(d, n):
                out[idx] = best[k]; idx += 1
            cand = out
            for k in range(n):
                pos[cand[k]] = k
            dlb[:] = 0
            real24_compute_arr_from(cand, arr, 0, D, S24, L_slice)

    return real24_tour_cost(best, D, S24, L_slice)


@njit(nogil=True, cache=False)
def real24_run_rdp_md(D, S24, L_slice, cand_list, time_limit, seed, beam_width=128):
    """Doğrudan 24-saatlik gerçek IGP hız matrisi S24 üzerinde Malandraki & Dial (1996) RDP-MD."""
    np.random.seed(seed)
    deadline = core.now() + time_limit
    n = D.shape[0]
    KL = min(15, cand_list.shape[1])
    best_tour = real24_td_nn_tour(D, S24, L_slice)
    best_cost = real24_tour_cost(best_tour, D, S24, L_slice)
    H = beam_width
    max_cand = H * (KL + 4)

    cur_tours = np.zeros((H, n), dtype=np.int64)
    cur_masks = np.zeros(H, dtype=np.uint64)
    cur_times = np.zeros(H, dtype=np.float64)
    nxt_tours = np.zeros((H, n), dtype=np.int64)
    nxt_masks = np.zeros(H, dtype=np.uint64)
    nxt_times = np.zeros(H, dtype=np.float64)
    seen_hashes = np.zeros(H, dtype=np.uint64)

    cand_parent = np.empty(max_cand, dtype=np.int64)
    cand_node = np.empty(max_cand, dtype=np.int64)
    cand_time = np.empty(max_cand, dtype=np.float64)
    cand_score = np.empty(max_cand, dtype=np.float64)
    cand_hash = np.empty(max_cand, dtype=np.uint64)
    sel_idx = np.empty(H, dtype=np.int64)
    sel_sc = np.empty(H, dtype=np.float64)

    passes = 0
    while passes < 4 and core.now() < deadline:
        passes += 1
        noise_amp = 0.0 if passes == 1 else (0.015 if (passes & 1) == 0 else 0.035)
        cur_tours[0, 0] = 0
        cur_masks[0] = np.uint64(1)
        cur_times[0] = 0.0
        cur_cnt = 1
        aborted = False
        for step in range(1, n):
            if (step & 7) == 0 and core.now() >= deadline:
                aborted = True
                break
            n_cand = 0
            for b in range(cur_cnt):
                u = cur_tours[b, step - 1]
                t_cur = cur_times[b]
                added = 0
                for jj in range(cand_list.shape[1]):
                    v = cand_list[u, jj]
                    bit = np.uint64(1) << np.uint64(v)
                    if (cur_masks[b] & bit) == 0 and v < 63:
                        t_arr = t_cur + real24_edge_tt(u, v, t_cur, D, S24, L_slice)
                        sc = t_arr * (1.0 + noise_amp * np.random.rand())
                        h = (np.uint64(v + 1) * np.uint64(0x9E3779B97F4A7C15)) ^ ((cur_masks[b] | bit) * np.uint64(0xBF58476D1CE4E5B9))
                        cand_parent[n_cand] = b
                        cand_node[n_cand] = v
                        cand_time[n_cand] = t_arr
                        cand_score[n_cand] = sc
                        cand_hash[n_cand] = h
                        n_cand += 1
                        added += 1
                        if added >= KL:
                            break
                if added == 0:
                    for v in range(1, n):
                        inv = False
                        for k in range(step):
                            if cur_tours[b, k] == v:
                                inv = True
                                break
                        if not inv:
                            t_arr = t_cur + real24_edge_tt(u, v, t_cur, D, S24, L_slice)
                            sc = t_arr * (1.0 + noise_amp * np.random.rand())
                            cand_parent[n_cand] = b
                            cand_node[n_cand] = v
                            cand_time[n_cand] = t_arr
                            cand_score[n_cand] = sc
                            cand_hash[n_cand] = np.uint64(n_cand + 1)
                            n_cand += 1
                            added += 1
                            if added >= 4:
                                break
            actual = 0
            for ci in range(n_cand):
                sc = cand_score[ci]
                if actual == H and sc >= sel_sc[actual - 1]:
                    continue
                pos_ins = actual if actual < H else H - 1
                if actual < H:
                    actual += 1
                while pos_ins > 0 and sc < sel_sc[pos_ins - 1]:
                    sel_sc[pos_ins] = sel_sc[pos_ins - 1]
                    sel_idx[pos_ins] = sel_idx[pos_ins - 1]
                    pos_ins -= 1
                sel_sc[pos_ins] = sc
                sel_idx[pos_ins] = ci
            for a_i in range(actual):
                ci = sel_idx[a_i]
                p_b = cand_parent[ci]
                v = cand_node[ci]
                for k in range(step):
                    nxt_tours[a_i, k] = cur_tours[p_b, k]
                nxt_tours[a_i, step] = v
                if v < 63:
                    nxt_masks[a_i] = cur_masks[p_b] | (np.uint64(1) << np.uint64(v))
                nxt_times[a_i] = cand_time[ci]
            for a_i in range(actual):
                for k in range(step + 1):
                    cur_tours[a_i, k] = nxt_tours[a_i, k]
                cur_masks[a_i] = nxt_masks[a_i]
                cur_times[a_i] = nxt_times[a_i]
            cur_cnt = actual
        if not aborted and cur_cnt > 0:
            for b in range(cur_cnt):
                u = cur_tours[b, n - 1]
                tot = cur_times[b] + real24_edge_tt(u, 0, cur_times[b], D, S24, L_slice)
                if tot < best_cost:
                    best_cost = tot
                    best_tour = cur_tours[b].copy()
    return best_cost


def build_real_24h_igp_instance(df_city: pd.DataFrame, n_nodes: int, synchronous: bool = False):
    """
    Gerçek şehir sensörlerinden (İBB İstanbul Avrupa Yakası veya METR-LA Los Angeles)
    doğrudan 24-saatlik (Z=24) parçalı-sabit ampirik hız matrisi S24[n_nodes, 24] üretir.
    Hiçbir sinüs yaklaşıklığı veya yapay faz ölçeklemesi içermez:
      - D[u, v]: Metrik sensör koordinatları arasındaki mesafe (metre)
      - S24[u, k]: k in {0..23} diliminde (06:00 başlangıçlı: h = (6 + k) % 24)
        sensör u'nun normalize gerçek saatlik hızı s_u(k) = V_u(h) / v_{u,max} in (0, 1].
      - synchronous=False ('Gercek_24Saat_Asenkron'): Her sensörün gerçek ölçülen
        24 saatlik hız dizisi kendi gerçek saatlerinde kullanılır.
      - synchronous=True ('Gercek_24Saat_Senkron_Kontrol'): Her sensörün 24 saatlik gerçek
        hız değerleri (genliği, min/maks hızı ve profil dağılımı) birebir korunur; yalnızca
        24 saatlik döngü üzerinde dairesel kaydırma yapılarak tüm sensörlerin en düşük hız
        (zirve tıkanıklık) saati şehir medyan zirve saatine (h_med*) hizalanır (Delta h* = 0).
    """
    df_s = df_city.copy()
    P_raw = df_s[["x_m", "y_m"]].values.astype(np.float64)
    keep_idx = [0]
    for i in range(1, len(df_s)):
        if min(math.hypot(P_raw[i, 0] - P_raw[j, 0], P_raw[i, 1] - P_raw[j, 1]) for j in keep_idx) >= 350.0:
            keep_idx.append(i)
    if len(keep_idx) >= n_nodes:
        df_s = df_s.iloc[keep_idx].reset_index(drop=True)

    ang = np.arctan2(df_s["y_m"].values, df_s["x_m"].values)
    rad = np.sqrt(df_s["x_m"].values ** 2 + df_s["y_m"].values ** 2)
    df_s["sort_key"] = np.floor((ang + np.pi) / (2.0 * np.pi) * 12.0) * 1e6 + rad
    df_s = df_s.sort_values("sort_key").reset_index(drop=True)
    idx_pick = np.linspace(0, len(df_s) - 1, n_nodes).round().astype(int)
    sub = df_s.iloc[idx_pick].reset_index(drop=True)

    P = sub[["x_m", "y_m"]].values.astype(np.float64)
    n = P.shape[0]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])

    v_all = sub[[f"v_{h:02d}" for h in range(24)]].values.astype(np.float64)
    v_day = sub[[f"v_{h:02d}" for h in range(6, 22)]].values.astype(np.float64)
    d_max = np.max(v_day, axis=1, keepdims=True)
    d_min = np.min(v_day, axis=1, keepdims=True)
    g_emp = (d_max - v_day) / np.maximum(d_max - d_min, 1e-6)
    amp_u = np.clip(
        (np.max(v_all, axis=1, keepdims=True) / np.maximum(np.min(v_all, axis=1, keepdims=True), 5.0) - 1.0) * 1.8,
        0.40,
        3.80,
    )

    pace16 = 1.0 + amp_u * g_emp
    S16_async = np.ascontiguousarray((1.0 / pace16).astype(np.float64))
    if not synchronous:
        S16 = S16_async
    else:
        S16 = np.ascontiguousarray(np.tile(np.mean(S16_async, axis=0, keepdims=True), (n, 1)))

    _, _, T_per = core.build_td_params(D, P, 1.0)
    L_slice = float((T_per * 1.65) / 16.0)
    return D, S16, L_slice


# =====================================================================
# 3. Q1 MODERN LİTERATÜR RAKİBİ: ALNS-TD (Ropke & Pisinger, 2006 +
#    Christiaens & Vanden Berghe, 2020 SISR + Regret-2 Onarım + Ayrı Kalibrasyon)
# =====================================================================

@njit(nogil=True, cache=False)
def destroy_string_sisr(cn, cp, rad_list, removed, rem, m, n):
    """
    Christiaens & Vanden Berghe (2020, Transportation Science) SISR (Slack Induction
    by String Removals): Mekânsal olarak komşu 2 ila 4 bitişik tur dizgisini (string)
    kesip çıkararak toplam m düğümü yıkar.
    """
    k_strings = 2 if m < 10 else (3 if m < 24 else 4)
    seed_u = np.random.randint(0, n)
    count = 0
    KR = rad_list.shape[1]
    r_idx = 0

    for s in range(k_strings):
        if count >= m:
            break
        rem_quota = (m - count) // (k_strings - s)
        if rem_quota < 1:
            rem_quota = 1
        curr = -1
        if s == 0:
            curr = seed_u
        else:
            while r_idx < KR:
                cand = rad_list[seed_u, r_idx]
                r_idx += 1
                if removed[cand] == 0:
                    curr = cand
                    break
            if curr == -1:
                for _ in range(20):
                    cand = np.random.randint(0, n)
                    if removed[cand] == 0:
                        curr = cand
                        break
        if curr == -1 or removed[curr] == 1:
            continue

        step = 0
        while step < rem_quota and count < m and removed[curr] == 0:
            removed[curr] = 1
            rem[count] = curr
            count += 1
            step += 1
            curr = cn[curr]

    while count < m and r_idx < KR:
        cand = rad_list[seed_u, r_idx]
        r_idx += 1
        if removed[cand] == 0:
            removed[cand] = 1
            rem[count] = cand
            count += 1
    while count < m:
        cand = np.random.randint(0, n)
        if removed[cand] == 0:
            removed[cand] = 1
            rem[count] = cand
            count += 1
    return count


@njit(nogil=True, cache=False)
def destroy_worst_delay(dt_edge, D, cn, removed, rem, m, n):
    """
    Ropke & Pisinger (2006) Worst-Removal: Gecikme cezası d_u = dt_edge[u] - D[u, cn[u]]
    en yüksek olan düğümleri stokastik turnuva ile seçip çıkarır.
    """
    count = 0
    while count < m:
        best_u = -1
        best_val = -1e18
        for _ in range(8):
            u = np.random.randint(0, n)
            if removed[u] == 0:
                val = dt_edge[u] - D[u, cn[u]]
                if val > best_val:
                    best_val = val
                    best_u = u
        if best_u == -1:
            for u in range(n):
                if removed[u] == 0:
                    best_u = u
                    break
        removed[best_u] = 1
        rem[count] = best_u
        count += 1
    return count


@njit(nogil=True, cache=False)
def eval_node_best2_tsplib(c, c0, old_p0, old_s0, forbid_c0_old, K, cand_list, removed, wp, wn, w_arr, w_dt, D, shift, amp, T_period, edge_seen, stamp):
    """
    Bir aday düğüm c için mevcut kısmi tur üzerindeki en iyi (best_d) ve
    ikinci en iyi (second_d) saat-duyarlı ekleme maliyetini ve en iyi kenarı hesaplar
    (Ropke & Pisinger, 2006 Regret-2 onarım operatörü için).
    """
    best_d = 1e30
    second_d = 1e30
    ba, bb = -1, -1
    best_tc = 0.0
    best_dt_ac = 0.0
    best_dt_cb = 0.0

    for j in range(K):
        v = cand_list[c, j]
        if removed[v] == 1:
            continue
        p = wp[v]
        if edge_seen[p] != stamp:
            edge_seen[p] = stamp
            if not (forbid_c0_old and c == c0 and p == old_p0 and v == old_s0):
                raw_dl = (D[p, c] + D[c, v]) * 1.03806 - w_dt[p]
                if raw_dl < second_d:
                    tp = w_arr[p]
                    dt_pc = core.edge_travel_time(p, c, tp, D, shift, amp, T_period)
                    tc = tp + dt_pc
                    dt_cv = core.edge_travel_time(c, v, tc, D, shift, amp, T_period)
                    dl = dt_pc + dt_cv - w_dt[p]
                    if dl < best_d:
                        second_d = best_d
                        best_d = dl
                        ba, bb = p, v
                        best_tc = tc
                        best_dt_ac = dt_pc
                        best_dt_cb = dt_cv
                    elif dl < second_d:
                        second_d = dl
        if edge_seen[v] != stamp:
            edge_seen[v] = stamp
            s = wn[v]
            if not (forbid_c0_old and c == c0 and v == old_p0 and s == old_s0):
                raw_dl = (D[v, c] + D[c, s]) * 1.03806 - w_dt[v]
                if raw_dl < second_d:
                    tv = w_arr[v]
                    dt_vc = core.edge_travel_time(v, c, tv, D, shift, amp, T_period)
                    tc2 = tv + dt_vc
                    dt_cs = core.edge_travel_time(c, s, tc2, D, shift, amp, T_period)
                    dl = dt_vc + dt_cs - w_dt[v]
                    if dl < best_d:
                        second_d = best_d
                        best_d = dl
                        ba, bb = v, s
                        best_tc = tc2
                        best_dt_ac = dt_vc
                        best_dt_cb = dt_cs
                    elif dl < second_d:
                        second_d = dl
    return best_d, second_d, ba, bb, best_tc, best_dt_ac, best_dt_cb


@njit(nogil=True, cache=False)
def solve_alns_td_tsplib(D, shift, amp, T_period, cand_list, rad_list, time_limit, seed, mmax, dev0):
    """
    Ropke & Pisinger (2006) ALNS-TD (TSPLIB Ichoua-tipi çekirdek üzerinde):
      - 4 Yıkım Operatörü: {0: Rastgele, 1: Shaw/Radyal, 2: SISR Dizgi Yıkımı, 3: Worst-Delay}
      - 3 Onarım Operatörü:
          * 0: Karıştırılmış Açgözlü Saat-Duyarlı Ekleme
          * 1: Gerilim-Öncelikli Gürültülü Saat-Duyarlı Ekleme
          * 2: Turnuva Regret-2 Saat-Duyarlı Ekleme (Ropke & Pisinger, 2006)
      - Adaptif Rulet Ağırlık Güncellemesi (gamma = 0.2, sigma_1 = 33, sigma_2 = 9, sigma_3 = 3)
    """
    np.random.seed(seed)
    t_start = core.now()
    deadline = t_start + time_limit
    n = D.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]

    cur = core.td_nearest_neighbor_tour(D, shift, amp, T_period)
    cn = np.empty(n, dtype=np.int64)
    cp = np.empty(n, dtype=np.int64)
    wn = np.empty(n, dtype=np.int64)
    wp = np.empty(n, dtype=np.int64)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    edge_seen = np.zeros(n, dtype=np.int64)
    rem = np.zeros(mmax + 2, dtype=np.int64)
    cand_tour = np.zeros(n, dtype=np.int64)

    for i in range(n):
        u = cur[i]
        cn[u] = cur[(i + 1) % n]
        cp[u] = cur[(i - 1) % n]

    cur_len, arr_t, tau, dt_edge = core.compute_node_tension_and_arr(
        cn, cp, D, shift, amp, T_period, cand_list
    )
    best_len = cur_len
    best_tour = np.empty(n, dtype=np.int64)
    u = 0
    for i in range(n):
        best_tour[i] = u
        u = cn[u]

    w_dest = np.ones(4, dtype=np.float64)
    s_dest = np.zeros(4, dtype=np.float64)
    u_dest = np.zeros(4, dtype=np.int64)

    w_rep = np.ones(3, dtype=np.float64)
    s_rep = np.zeros(3, dtype=np.float64)
    u_rep = np.zeros(3, dtype=np.int64)

    dev = dev0
    it = 0
    stamp = 0

    while True:
        it += 1
        if (it & 63) == 0:
            t_now = core.now()
            if t_now >= deadline:
                break
            prog = min(1.0, (t_now - t_start) / time_limit)
            dev = dev0 * (1.0 - prog)
            for d_i in range(4):
                if u_dest[d_i] > 0:
                    w_dest[d_i] = max(0.15, 0.8 * w_dest[d_i] + 0.2 * (s_dest[d_i] / u_dest[d_i]))
                s_dest[d_i] = 0.0
                u_dest[d_i] = 0
            for r_i in range(3):
                if u_rep[r_i] > 0:
                    w_rep[r_i] = max(0.15, 0.8 * w_rep[r_i] + 0.2 * (s_rep[r_i] / u_rep[r_i]))
                s_rep[r_i] = 0.0
                u_rep[r_i] = 0

        sum_wd = w_dest[0] + w_dest[1] + w_dest[2] + w_dest[3]
        rv = np.random.rand() * sum_wd
        acc = 0.0
        d_op = 3
        for d_i in range(4):
            acc += w_dest[d_i]
            if rv <= acc:
                d_op = d_i
                break

        sum_wr = w_rep[0] + w_rep[1] + w_rep[2]
        rv_r = np.random.rand() * sum_wr
        if rv_r <= w_rep[0]:
            r_op = 0
        elif rv_r <= w_rep[0] + w_rep[1]:
            r_op = 1
        else:
            r_op = 2

        u_dest[d_op] += 1
        u_rep[r_op] += 1

        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr_t[i]
            w_dt[i] = dt_edge[i]

        max_m = min(mmax, max(2, n // 2))
        m = np.random.randint(2, max_m + 1)

        if d_op == 0:
            cnt = 0
            while cnt < m:
                cand = np.random.randint(0, n)
                if removed[cand] == 0:
                    removed[cand] = 1
                    rem[cnt] = cand
                    cnt += 1
        elif d_op == 1:
            c0 = np.random.randint(0, n)
            removed[c0] = 1
            rem[0] = c0
            cnt = 1
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1
        elif d_op == 2:
            cnt = destroy_string_sisr(wn, wp, rad_list, removed, rem, m, n)
        else:
            cnt = destroy_worst_delay(w_dt, D, wn, removed, rem, m, n)

        c0 = rem[0]
        old_p0 = cp[c0]
        old_s0 = cn[c0]
        forbid_c0_old = np.random.rand() < 0.50

        for r in range(cnt):
            u = rem[r]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            w_dt[p] = core.edge_travel_time(p, s, w_arr[p], D, shift, amp, T_period)

        for r in range(cnt - 1, 0, -1):
            q = np.random.randint(0, r + 1)
            rem[r], rem[q] = rem[q], rem[r]

        if r_op == 1:
            for i in range(cnt - 1):
                best_k = i
                best_v = tau[rem[i]]
                for j in range(i + 1, cnt):
                    if tau[rem[j]] > best_v:
                        best_v = tau[rem[j]]
                        best_k = j
                if best_k != i:
                    rem[i], rem[best_k] = rem[best_k], rem[i]

        for r in range(cnt):
            if r_op == 2 and (cnt - r) > 1:
                # Turnuva Regret-2 (Ropke & Pisinger, 2006): Kalan düğümlerden en fazla
                # 3 adayı değerlendir, pişmanlığı (second_d - best_d) en yüksek olanı seç
                t_lim = min(3, cnt - r)
                pick_idx = r
                best_regret = -1e30
                ba, bb = -1, -1
                best_tc = 0.0
                best_dt_ac = 0.0
                best_dt_cb = 0.0
                for t_i in range(t_lim):
                    c_try = rem[r + t_i]
                    stamp += 1
                    b1, b2, t_ba, t_bb, t_tc, t_ac, t_cb = eval_node_best2_tsplib(
                        c_try, c0, old_p0, old_s0, forbid_c0_old, K, cand_list, removed,
                        wp, wn, w_arr, w_dt, D, shift, amp, T_period, edge_seen, stamp
                    )
                    reg = (b2 - b1) if b2 < 1e29 else b1
                    if reg > best_regret:
                        best_regret = reg
                        pick_idx = r + t_i
                        ba, bb = t_ba, t_bb
                        best_tc = t_tc
                        best_dt_ac = t_ac
                        best_dt_cb = t_cb
                if pick_idx != r:
                    rem[r], rem[pick_idx] = rem[pick_idx], rem[r]
                c = rem[r]
            else:
                c = rem[r]
                stamp += 1
                best_d, _, ba, bb, best_tc, best_dt_ac, best_dt_cb = eval_node_best2_tsplib(
                    c, c0, old_p0, old_s0, forbid_c0_old, K, cand_list, removed,
                    wp, wn, w_arr, w_dt, D, shift, amp, T_period, edge_seen, stamp
                )

            if ba < 0:
                bv, bdist = -1, 1e30
                for v in range(n):
                    if removed[v] == 0 and D[c, v] < bdist:
                        bdist = D[c, v]
                        bv = v
                ba, bb = wp[bv], bv
                best_dt_ac = core.edge_travel_time(ba, c, w_arr[ba], D, shift, amp, T_period)
                best_tc = w_arr[ba] + best_dt_ac
                best_dt_cb = core.edge_travel_time(c, bb, best_tc, D, shift, amp, T_period)
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            w_arr[c] = best_tc
            w_dt[ba] = best_dt_ac
            w_dt[c] = best_dt_cb
            removed[c] = 0

        u = 0
        for i in range(n):
            cand_tour[i] = u
            u = wn[u]
        f = core.td_tour_cost(cand_tour, D, shift, amp, T_period)
        if f <= best_len * (1.0 + dev):
            if f < best_len - 1e-9:
                s_dest[d_op] += 33.0
                s_rep[r_op] += 33.0
            elif f < cur_len - 1e-9:
                s_dest[d_op] += 9.0
                s_rep[r_op] += 9.0
            else:
                s_dest[d_op] += 3.0
                s_rep[r_op] += 3.0
            cur_len = f
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            _, arr_t, tau, dt_edge = core.compute_node_tension_and_arr(
                cn, cp, D, shift, amp, T_period, cand_list
            )
            if f < best_len - 1e-9:
                best_len = f
                best_tour = cand_tour.copy()

    return best_len, best_tour, it


@njit(nogil=True, cache=False)
def real24_solve_alns_td(D, S24, L_slice, cand_list, rad_list, time_limit, seed, mmax, dev0):
    """
    Doğrudan 24-saatlik gerçek IGP hız matrisi S24 üzerinde çalışan ALNS-TD
    (4 yıkım + Regret-2 dahil 3 saat-duyarlı onarım operatörü).
    """
    np.random.seed(seed)
    t_start = core.now()
    deadline = t_start + time_limit
    n = D.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]

    cur = real24_td_nn_tour(D, S24, L_slice)
    cn = np.empty(n, dtype=np.int64)
    cp = np.empty(n, dtype=np.int64)
    wn = np.empty(n, dtype=np.int64)
    wp = np.empty(n, dtype=np.int64)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    edge_seen = np.zeros(n, dtype=np.int64)
    rem = np.zeros(mmax + 2, dtype=np.int64)
    cand_tour = np.zeros(n, dtype=np.int64)

    for i in range(n):
        u = cur[i]
        cn[u] = cur[(i + 1) % n]
        cp[u] = cur[(i - 1) % n]

    cur_len, arr_t, tau, dt_edge = real24_tension_and_arr(cn, cp, D, S24, L_slice, cand_list)
    best_len = cur_len
    best_tour = cur.copy()

    w_dest = np.ones(4, dtype=np.float64)
    s_dest = np.zeros(4, dtype=np.float64)
    u_dest = np.zeros(4, dtype=np.int64)

    w_rep = np.ones(3, dtype=np.float64)
    s_rep = np.zeros(3, dtype=np.float64)
    u_rep = np.zeros(3, dtype=np.int64)

    dev = dev0
    it = 0
    stamp = 0
    max_m = min(mmax, max(3, n // 3))

    while True:
        it += 1
        if (it & 63) == 0:
            t_now = core.now()
            if t_now >= deadline:
                break
            prog = min(1.0, (t_now - t_start) / time_limit)
            dev = dev0 * (1.0 - prog)
            for d_i in range(4):
                if u_dest[d_i] > 0:
                    w_dest[d_i] = max(0.15, 0.8 * w_dest[d_i] + 0.2 * (s_dest[d_i] / u_dest[d_i]))
                s_dest[d_i] = 0.0
                u_dest[d_i] = 0
            for r_i in range(3):
                if u_rep[r_i] > 0:
                    w_rep[r_i] = max(0.15, 0.8 * w_rep[r_i] + 0.2 * (s_rep[r_i] / u_rep[r_i]))
                s_rep[r_i] = 0.0
                u_rep[r_i] = 0

        sum_wd = w_dest[0] + w_dest[1] + w_dest[2] + w_dest[3]
        rv = np.random.rand() * sum_wd
        acc = 0.0
        d_op = 3
        for d_i in range(4):
            acc += w_dest[d_i]
            if rv <= acc:
                d_op = d_i
                break

        sum_wr = w_rep[0] + w_rep[1] + w_rep[2]
        rv_r = np.random.rand() * sum_wr
        r_op = 0 if rv_r <= w_rep[0] else (1 if rv_r <= w_rep[0] + w_rep[1] else 2)

        u_dest[d_op] += 1
        u_rep[r_op] += 1

        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr_t[i]
            w_dt[i] = dt_edge[i]

        m = np.random.randint(2, max_m + 1)

        if d_op == 0:
            cnt = 0
            while cnt < m:
                cand = np.random.randint(0, n)
                if removed[cand] == 0:
                    removed[cand] = 1
                    rem[cnt] = cand
                    cnt += 1
        elif d_op == 1:
            c0 = np.random.randint(0, n)
            removed[c0] = 1
            rem[0] = c0
            cnt = 1
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1
        elif d_op == 2:
            cnt = destroy_string_sisr(wn, wp, rad_list, removed, rem, m, n)
        else:
            cnt = destroy_worst_delay(w_dt, D, wn, removed, rem, m, n)

        c0 = rem[0]
        old_p0 = cp[c0]
        old_s0 = cn[c0]
        forbid_c0_old = np.random.rand() < 0.50

        for r in range(cnt):
            u = rem[r]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            w_dt[p] = real24_edge_tt(p, s, w_arr[p], D, S24, L_slice)

        for r in range(cnt - 1, 0, -1):
            q = np.random.randint(0, r + 1)
            rem[r], rem[q] = rem[q], rem[r]

        if r_op == 1:
            for i in range(cnt - 1):
                best_k = i
                best_v = tau[rem[i]]
                for j in range(i + 1, cnt):
                    if tau[rem[j]] > best_v:
                        best_v = tau[rem[j]]
                        best_k = j
                if best_k != i:
                    rem[i], rem[best_k] = rem[best_k], rem[i]

        for r in range(cnt):
            t_lim = min(3, cnt - r) if (r_op == 2 and (cnt - r) > 1) else 1
            pick_idx = r
            best_regret = -1e30
            ba, bb = -1, -1
            best_tc = 0.0
            best_dt_ac = 0.0
            best_dt_cb = 0.0
            for t_i in range(t_lim):
                c_try = rem[r + t_i]
                b1 = 1e30
                b2 = 1e30
                t_ba, t_bb = -1, -1
                t_tc, t_ac, t_cb = 0.0, 0.0, 0.0
                stamp += 1
                for j in range(K):
                    v = cand_list[c_try, j]
                    if removed[v] == 1:
                        continue
                    p = wp[v]
                    if edge_seen[p] != stamp:
                        edge_seen[p] = stamp
                        if not (forbid_c0_old and c_try == c0 and p == old_p0 and v == old_s0):
                            raw_dl = (D[p, c_try] + D[c_try, v]) - w_dt[p]
                            if raw_dl < b2:
                                tp = w_arr[p]
                                dt_pc = real24_edge_tt(p, c_try, tp, D, S24, L_slice)
                                tc = tp + dt_pc
                                dt_cv = real24_edge_tt(c_try, v, tc, D, S24, L_slice)
                                dl = dt_pc + dt_cv - w_dt[p]
                                if dl < b1:
                                    b2 = b1
                                    b1 = dl
                                    t_ba, t_bb = p, v
                                    t_tc, t_ac, t_cb = tc, dt_pc, dt_cv
                                elif dl < b2:
                                    b2 = dl
                    if edge_seen[v] != stamp:
                        edge_seen[v] = stamp
                        s = wn[v]
                        if not (forbid_c0_old and c_try == c0 and v == old_p0 and s == old_s0):
                            raw_dl = (D[v, c_try] + D[c_try, s]) - w_dt[v]
                            if raw_dl < b2:
                                tv = w_arr[v]
                                dt_vc = real24_edge_tt(v, c_try, tv, D, S24, L_slice)
                                tc2 = tv + dt_vc
                                dt_cs = real24_edge_tt(c_try, s, tc2, D, S24, L_slice)
                                dl = dt_vc + dt_cs - w_dt[v]
                                if dl < b1:
                                    b2 = b1
                                    b1 = dl
                                    t_ba, t_bb = v, s
                                    t_tc, t_ac, t_cb = tc2, dt_vc, dt_cs
                                elif dl < b2:
                                    b2 = dl
                reg = (b2 - b1) if (t_lim > 1 and b2 < 1e29) else -b1
                if reg > best_regret:
                    best_regret = reg
                    pick_idx = r + t_i
                    ba, bb = t_ba, t_bb
                    best_tc, best_dt_ac, best_dt_cb = t_tc, t_ac, t_cb
            if pick_idx != r:
                rem[r], rem[pick_idx] = rem[pick_idx], rem[r]
            c = rem[r]
            if ba < 0:
                bv, bdist = -1, 1e30
                for v in range(n):
                    if removed[v] == 0 and D[c, v] < bdist:
                        bdist = D[c, v]
                        bv = v
                ba, bb = wp[bv], bv
                best_dt_ac = real24_edge_tt(ba, c, w_arr[ba], D, S24, L_slice)
                best_tc = w_arr[ba] + best_dt_ac
                best_dt_cb = real24_edge_tt(c, bb, best_tc, D, S24, L_slice)
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            w_arr[c] = best_tc
            w_dt[ba] = best_dt_ac
            w_dt[c] = best_dt_cb
            removed[c] = 0

        u = 0
        for i in range(n):
            cand_tour[i] = u
            u = wn[u]
        f = real24_tour_cost(cand_tour, D, S24, L_slice)
        if f <= best_len * (1.0 + dev):
            if f < best_len - 1e-9:
                s_dest[d_op] += 33.0
                s_rep[r_op] += 33.0
            elif f < cur_len - 1e-9:
                s_dest[d_op] += 9.0
                s_rep[r_op] += 9.0
            else:
                s_dest[d_op] += 3.0
                s_rep[r_op] += 3.0
            cur_len = f
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            _, arr_t, tau, dt_edge = real24_tension_and_arr(cn, cp, D, S24, L_slice, cand_list)
            if f < best_len - 1e-9:
                best_len = f
                best_tour = cand_tour.copy()

    return best_len, it, best_tour


# =====================================================================
# 4. S9 GERÇEK 24-SAAT IGP DENEYİ VE S10 ALNS-TD (AYRI KALİBRASYON + 60s)
# =====================================================================

def _real24_seed_worker(args):
    D, S24, L_slice, cand, rad, budget_s, seed, m_cap, dev0, m_alns, dev_alns = args
    c_rs, it_rs, _ = real24_solve_rr(D, S24, L_slice, cand, rad, budget_s, seed, m_cap, dev0, 1, False)
    c_rt, it_rt, _ = real24_solve_rr(D, S24, L_slice, cand, rad, budget_s, seed, m_cap, dev0, 1, True)
    c_gt, _, _ = real24_solve_rr(D, S24, L_slice, cand, rad, budget_s, seed, m_cap, dev0, 2, True)
    c_il = real24_run_ils_td_plus(D, S24, L_slice, cand, budget_s, seed)
    c_al, _, _ = real24_solve_alns_td(D, S24, L_slice, cand, rad, budget_s, seed, m_alns, dev_alns)
    return float(c_rs), float(c_rt), float(c_gt), float(c_il), float(c_al), int(it_rs), int(it_rt)


def tune_alns_td_separately(runs: int = 15, workers: int = 12):
    """
    S10-A: ALNS-TD (Regret-2 dahil) için geliştirme setinde (eil51 ve kroA100)
    ayrı hiperparametre kalibrasyonu (mmax in {12, 20, 28} x dev0 in {0.02, 0.04, 0.08}).
    """
    print("[S10-A] ALNS-TD (Regret-2 dahil) için ayrı hiperparametre kalibrasyonu yürütülüyor...")
    insts = {}
    for nm, b in [("eil51", 1.0), ("kroA100", 2.0)]:
        D, _, sh, am, Tp, cand, rad, lb = core.prepare_instance(nm, 1.0)
        insts[nm] = (D, sh, am, Tp, cand, rad, lb, b)

    grid = [(m, d) for m in (12, 20, 28) for d in (0.02, 0.04, 0.08)]
    rows = []
    best_pair = (20, 0.04)
    best_score = 1e30

    for mmax_g, dev0_g in grid:
        tasks = []
        for nm, (D, sh, am, Tp, cand, rad, lb, b) in insts.items():
            for r in range(runs):
                seed = 81000 + r * 37
                tasks.append((D, sh, am, Tp, cand, rad, nm, seed, b, mmax_g, dev0_g))
        res_map = {"eil51": [], "kroA100": []}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for nm, _, cost, _ in ex.map(_alns_large_worker, tasks):
                res_map[nm].append(cost)
        g_eil = (np.mean(res_map["eil51"]) - insts["eil51"][6]) / insts["eil51"][6] * 100.0
        g_kro = (np.mean(res_map["kroA100"]) - insts["kroA100"][6]) / insts["kroA100"][6] * 100.0
        mean_g = 0.5 * (g_eil + g_kro)
        rows.append({
            "mmax": mmax_g,
            "dev0": dev0_g,
            "eil51_lb_gap_pct": round(float(g_eil), 3),
            "kroA100_lb_gap_pct": round(float(g_kro), 3),
            "mean_lb_gap_pct": round(float(mean_g), 3),
        })
        print(f"  ALNS-TD tune (mmax={mmax_g:2d}, dev0={dev0_g:.2f}) -> eil51={g_eil:.2f}%, kroA100={g_kro:.2f}%, Ort={mean_g:.3f}%")
        if mean_g < best_score:
            best_score = mean_g
            best_pair = (mmax_g, dev0_g)

    pd.DataFrame(rows).to_csv(BASE_DIR / "results_supp_alns_tune.csv", index=False)
    print(f"[S10-A] ALNS-TD ayrı kalibrasyon optimumu seçildi: mmax={best_pair[0]}, dev0={best_pair[1]:.2f} (Ort.%LB={best_score:.3f}%)")
    return best_pair


def run_real_traffic_experiments(
    df_ibb: pd.DataFrame,
    df_metr: pd.DataFrame,
    alns_params=(20, 0.04),
    runs: int = 30,
    workers: int = 12,
):
    """
    S9: İBB İstanbul Avrupa Yakası (N=450) ve METR-LA Los Angeles (N=207) gerçek
    24-saatlik parçalı-sabit IGP hız profilleri üzerinde (hiçbir sinüs yaklaşıklığı olmadan)
    Gercek_Asenkron ve Gercek_Senkron_Kontrol (s_u = 0) karşılaştırması.
    """
    mmax, dev0 = core.load_tuned()
    m_alns, dev_alns = alns_params
    configs = [
        ("ibb_ist16", "İBB İstanbul (Avrupa)", df_ibb, 16, 0.35),
        ("ibb_ist60", "İBB İstanbul (Avrupa)", df_ibb, 60, 1.20),
        ("ibb_ist120", "İBB İstanbul (Avrupa)", df_ibb, 120, 2.00),
        ("metr_la16", "METR-LA Los Angeles", df_metr, 16, 0.35),
        ("metr_la60", "METR-LA Los Angeles", df_metr, 60, 1.20),
        ("metr_la120", "METR-LA Los Angeles", df_metr, 120, 2.00),
    ]

    out_rows = []
    for inst_id, city_name, df_city, n_nodes, budget_s in configs:
        for sync_flag, regime_name in [(False, "Gercek_Asenkron"), (True, "Gercek_Senkron_Kontrol")]:
            D, S24, L_slice = build_real_24h_igp_instance(df_city, n_nodes, synchronous=sync_flag)
            cand = core.build_cand_list(D, min(core.K_CAND, n_nodes - 1))
            rad = core.build_cand_list(D, min(core.K_RAD, n_nodes - 1))
            m_cap = min(mmax, max(4, n_nodes // 3))
            m_alns_cap = min(m_alns, max(4, n_nodes // 3))

            opt_hk = np.nan
            if n_nodes <= 16:
                opt_hk = float(real24_held_karp_exact(D, S24, L_slice))

            bw = 256 if n_nodes <= 45 else (96 if n_nodes <= 200 else 48)
            rdp_cost = float(real24_run_rdp_md(D, S24, L_slice, cand, budget_s, 12345, bw))

            tasks = []
            for r in range(runs):
                seed = 70000 + r * 97 + n_nodes * 13 + (500 if sync_flag else 0)
                tasks.append((D, S24, L_slice, cand, rad, budget_s, seed, m_cap, dev0, m_alns_cap, dev_alns))

            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_real24_seed_worker, tasks))

            res_rad_stat = np.array([x[0] for x in results], dtype=np.float64)
            res_rad_td = np.array([x[1] for x in results], dtype=np.float64)
            res_ger_td = np.array([x[2] for x in results], dtype=np.float64)
            res_ilstd = np.array([x[3] for x in results], dtype=np.float64)
            res_alns = np.array([x[4] for x in results], dtype=np.float64)
            it_rad_stat = np.array([x[5] for x in results], dtype=np.float64)
            it_rad_td = np.array([x[6] for x in results], dtype=np.float64)

            diff_b_pct = (res_rad_td.mean() - res_rad_stat.mean()) / res_rad_stat.mean() * 100.0
            p_b = core.mwu_p(res_rad_td, res_rad_stat)
            diff_ger_vs_rad_pct = (res_ger_td.mean() - res_rad_td.mean()) / res_rad_td.mean() * 100.0
            p_ger = core.mwu_p(res_ger_td, res_rad_td)
            diff_ger_vs_alns_pct = (res_ger_td.mean() - res_alns.mean()) / res_alns.mean() * 100.0
            p_alns = core.mwu_p(res_ger_td, res_alns)

            hk_hits_stat = int(np.sum(np.abs(res_rad_stat - opt_hk) / opt_hk <= 1e-5)) if not np.isnan(opt_hk) else -1
            hk_hits_td = int(np.sum(np.abs(res_rad_td - opt_hk) / opt_hk <= 1e-5)) if not np.isnan(opt_hk) else -1
            hk_hits_ger = int(np.sum(np.abs(res_ger_td - opt_hk) / opt_hk <= 1e-5)) if not np.isnan(opt_hk) else -1
            hk_hits_alns = int(np.sum(np.abs(res_alns - opt_hk) / opt_hk <= 1e-5)) if not np.isnan(opt_hk) else -1

            row = {
                "instance": inst_id,
                "city": city_name,
                "n": n_nodes,
                "regime": regime_name,
                "budget_s": budget_s,
                "opt_hk": round(opt_hk, 4) if not np.isnan(opt_hk) else np.nan,
                "rdp_mean": round(float(rdp_cost), 3),
                "ilstd_plus_mean": round(float(res_ilstd.mean()), 3),
                "alns_td_mean": round(float(res_alns.mean()), 3),
                "rad_stat_mean": round(float(res_rad_stat.mean()), 3),
                "rad_td_mean": round(float(res_rad_td.mean()), 3),
                "ger_td_mean": round(float(res_ger_td.mean()), 3),
                "rel_diff_b_radtd_vs_stat_pct": round(float(diff_b_pct), 3),
                "p_b_radtd_vs_stat": float(p_b),
                "rel_diff_ger_vs_radtd_pct": round(float(diff_ger_vs_rad_pct), 3),
                "p_ger_vs_radtd": float(p_ger),
                "rel_diff_ger_vs_alns_pct": round(float(diff_ger_vs_alns_pct), 3),
                "p_ger_vs_alns": float(p_alns),
                "iter_ratio_stat_over_td": round(float(it_rad_stat.mean() / max(1.0, it_rad_td.mean())), 2),
                "hk_hits30_stat": hk_hits_stat,
                "hk_hits30_radtd": hk_hits_td,
                "hk_hits30_gertd": hk_hits_ger,
                "hk_hits30_alns": hk_hits_alns,
            }
            out_rows.append(row)
            print(
                f"[S9-24H] {inst_id:10s} | {regime_name:22s} | Stat={row['rad_stat_mean']:.1f} "
                f"RadTD={row['rad_td_mean']:.1f} (B={row['rel_diff_b_radtd_vs_stat_pct']:+.2f}%, p={p_b:.4f}) "
                f"GerTD={row['ger_td_mean']:.1f} ALNS={row['alns_td_mean']:.1f} ILS+={row['ilstd_plus_mean']:.1f}"
            )

    df_out = pd.DataFrame(out_rows)
    out_csv = BASE_DIR / "results_supp_real_traffic.csv"
    df_out.to_csv(out_csv, index=False)
    print("[S9-24H] Doğrudan 24-saat IGP gerçek trafik TD-TSP sonuçları kaydedildi:", out_csv)
    return df_out


def _alns_large_worker(task):
    D, shift, amp, Tp, cand, rad, inst_name, seed, budget, mmax, dev0 = task
    cost, _, it = solve_alns_td_tsplib(D, shift, amp, Tp, cand, rad, budget, seed, mmax, dev0)
    return inst_name, seed, float(cost), int(it)


def run_alns_q1_comparison(alns_params=(20, 0.04), runs: int = 30, workers: int = 12):
    """
    S10-B: Ayrı kalibre edilmiş ve Regret-2 eklenmiş ALNS-TD'yi 10 büyük TSPLIB haritasında
    (442 <= n <= 1323) koşturur ve ayrıca pr1002 ile d1291 üzerinde 60 saniyelik uzun bütçe
    yakınsama (anytime) karşılaştırması yapar.
    """
    m_alns, dev_alns = alns_params
    mmax_rr, dev0_rr = core.load_tuned()
    df_large = pd.read_csv(BASE_DIR / "results_supp_large_scale.csv")

    inst_data = {}
    tasks = []
    for _, row in df_large.iterrows():
        inst = row["instance"]
        budget = float(row["budget_s"])
        D, _, shift, amp, Tp, cand, rad, _ = supp.prepare_instance(inst, 1.0)
        inst_data[inst] = (D, shift, amp, Tp, cand, rad)
        for r in range(runs):
            seed = 91000 + r * 101
            tasks.append((D, shift, amp, Tp, cand, rad, inst, seed, budget, m_alns, dev_alns))

    print(
        f"[S10-B] 10 büyük TSPLIB haritasında ayrı kalibreli Regret-2 ALNS-TD({m_alns},{dev_alns:.2f}) "
        f"koşturuluyor ({len(tasks)} koşu, {workers} iş parçacığı)..."
    )
    raw_costs = {row["instance"]: [] for _, row in df_large.iterrows()}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_alns_large_worker, t) for t in tasks]
        for f in as_completed(futs):
            inst, seed, cost, _ = f.result()
            raw_costs[inst].append((seed, cost))

    alns_rows = []
    for _, row in df_large.iterrows():
        inst = row["instance"]
        lb = float(row["lb"])
        n = int(row["n"])
        budget = float(row["budget_s"])
        pairs = sorted(raw_costs[inst], key=lambda x: x[0])
        alns_arr = np.array([c for _, c in pairs], dtype=np.float64)
        alns_lb_gap = (alns_arr.mean() - lb) / lb * 100.0

        rad_td_mean = lb * (1.0 + float(row["rad_td_lb_gap_pct"]) / 100.0)
        ger_td_mean = lb * (1.0 + float(row["ger_td_lb_gap_pct"]) / 100.0)

        diff_ger_vs_alns = (ger_td_mean - alns_arr.mean()) / alns_arr.mean() * 100.0
        diff_rad_vs_alns = (rad_td_mean - alns_arr.mean()) / alns_arr.mean() * 100.0

        alns_rows.append({
            "instance": inst,
            "n": n,
            "budget_s": budget,
            "lb": lb,
            "rad_stat_lb_gap_pct": round(float(row["rad_stat_lb_gap_pct"]), 3),
            "ilstd_plus_lb_gap_pct": round(float(row["ilstd_plus_lb_gap_pct"]), 3),
            "alns_td_lb_gap_pct": round(float(alns_lb_gap), 3),
            "rad_td_lb_gap_pct": round(float(row["rad_td_lb_gap_pct"]), 3),
            "ger_td_lb_gap_pct": round(float(row["ger_td_lb_gap_pct"]), 3),
            "alns_td_mean": round(float(alns_arr.mean()), 2),
            "alns_td_sd": round(float(alns_arr.std(ddof=1)), 2),
            "rad_td_mean": round(float(rad_td_mean), 2),
            "ger_td_mean": round(float(ger_td_mean), 2),
            "rel_diff_radtd_vs_alns_pct": round(float(diff_rad_vs_alns), 3),
            "rel_diff_gertd_vs_alns_pct": round(float(diff_ger_vs_alns), 3),
        })
        print(
            f"[S10-B] {inst:8s} (n={n:4d}) | ALNS-TD %LB={alns_lb_gap:.2f}% | "
            f"Rad|TD %LB={row['rad_td_lb_gap_pct']:.2f}% | Ger|TD %LB={row['ger_td_lb_gap_pct']:.2f}% "
            f"(Ger vs ALNS: {diff_ger_vs_alns:+.2f}%)"
        )

    df_alns = pd.DataFrame(alns_rows)
    out_csv = BASE_DIR / "results_supp_alns_q1.csv"
    df_alns.to_csv(out_csv, index=False)
    print("[S10-B] ALNS-TD büyük ölçek kıyaslama tablosu kaydedildi:", out_csv)

    # S10-C: 60 saniyelik uzun bütçe yakınsama (pr1002 ve d1291, 10 koşu x 60 sn paralel)
    print("[S10-C] pr1002 ve d1291 üzerinde 60 saniyelik uzun bütçe yakınsama kontrolü yürütülüyor (10 koşu)...")
    conv_rows = []
    for inst in ("pr1002", "d1291"):
        D, _, shift, amp, Tp, cand, rad, lb = supp.prepare_instance(inst, 1.0)
        for b_long in (14.0, 60.0):
            def _single_conv_task(t_args):
                m_code, r_idx = t_args
                s = 95000 + r_idx * 131
                if m_code == "rt":
                    c, _, _ = core.solve_rr(D, shift, amp, Tp, cand, rad, b_long, s, mmax_rr, dev0_rr, 1, True)
                elif m_code == "gt":
                    c, _, _ = core.solve_rr(D, shift, amp, Tp, cand, rad, b_long, s, mmax_rr, dev0_rr, 2, True)
                else:
                    c, _, _ = solve_alns_td_tsplib(D, shift, amp, Tp, cand, rad, b_long, s, m_alns, dev_alns)
                return m_code, r_idx, float(c)

            all_conv_tasks = [(mc, ri) for ri in range(10) for mc in ("rt", "gt", "al")]
            with ThreadPoolExecutor(max_workers=min(workers, 15)) as ex:
                out_conv = list(ex.map(_single_conv_task, all_conv_tasks))
            rt_arr = np.array([c for mc, _, c in sorted(out_conv, key=lambda x: x[1]) if mc == "rt"])
            gt_arr = np.array([c for mc, _, c in sorted(out_conv, key=lambda x: x[1]) if mc == "gt"])
            al_arr = np.array([c for mc, _, c in sorted(out_conv, key=lambda x: x[1]) if mc == "al"])
            rt_gap = (rt_arr.mean() - lb) / lb * 100.0
            gt_gap = (gt_arr.mean() - lb) / lb * 100.0
            al_gap = (al_arr.mean() - lb) / lb * 100.0
            d_gt_al = (gt_arr.mean() - al_arr.mean()) / al_arr.mean() * 100.0
            p_gt_al = core.mwu_p(gt_arr, al_arr)
            conv_rows.append({
                "instance": inst,
                "budget_s": b_long,
                "rad_td_lb_gap_pct": round(float(rt_gap), 3),
                "ger_td_lb_gap_pct": round(float(gt_gap), 3),
                "alns_td_lb_gap_pct": round(float(al_gap), 3),
                "rel_diff_gertd_vs_alns_pct": round(float(d_gt_al), 3),
                "p_gertd_vs_alns": float(p_gt_al),
            })
            print(
                f"  [60s Kontrol] {inst:7s} ({b_long:4.0f}s) | Rad|TD={rt_gap:.2f}% | "
                f"Ger|TD={gt_gap:.2f}% | ALNS-TD={al_gap:.2f}% (Ger vs ALNS: {d_gt_al:+.2f}%, p={p_gt_al:.4f})"
            )
    pd.DataFrame(conv_rows).to_csv(BASE_DIR / "results_supp_alns_conv60s.csv", index=False)
    return df_alns


def main():
    t0 = time.perf_counter()
    core.warmup_jit()
    D_w, P_w, sh_w, am_w, Tp_w, cand_w, rad_w, _ = core.prepare_instance("eil51", 1.0)
    # Tek iş parçacığında tüm @njit fonksiyonlarını önceden derle (ThreadPool yarışı önlenir)
    core.solve_rr(D_w, sh_w, am_w, Tp_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 1, False)
    core.solve_rr(D_w, sh_w, am_w, Tp_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 1, True)
    core.solve_rr(D_w, sh_w, am_w, Tp_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 2, True)
    supp.run_ils_td_plus(D_w, sh_w, am_w, Tp_w, cand_w, 0.02, 1)
    supp.run_rdp_md(D_w, sh_w, am_w, Tp_w, cand_w, 0.02, 1, 32)
    supp.held_karp_td_exact(D_w[:10, :10], sh_w[:10], am_w[:10], Tp_w)
    solve_alns_td_tsplib(D_w, sh_w, am_w, Tp_w, cand_w, rad_w, 0.02, 1, 6, 0.01)

    S24_w = np.full((D_w.shape[0], 24), 0.75, dtype=np.float64)
    L_w = float(Tp_w / 16.0)
    real24_solve_rr(D_w, S24_w, L_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 1, False)
    real24_solve_rr(D_w, S24_w, L_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 1, True)
    real24_solve_rr(D_w, S24_w, L_w, cand_w, rad_w, 0.02, 1, 6, 0.01, 2, True)
    real24_run_ils_td_plus(D_w, S24_w, L_w, cand_w, 0.02, 1)
    real24_run_rdp_md(D_w, S24_w, L_w, cand_w, 0.02, 1, 32)
    real24_held_karp_exact(D_w[:10, :10], S24_w[:10], L_w)
    real24_solve_alns_td(D_w, S24_w, L_w, cand_w, rad_w, 0.02, 1, 6, 0.01)

    df_ibb, df_metr, _ = fetch_and_prepare_real_traffic()
    alns_best_params = tune_alns_td_separately(runs=15, workers=12)
    run_real_traffic_experiments(df_ibb, df_metr, alns_params=alns_best_params, runs=30, workers=12)
    run_alns_q1_comparison(alns_params=alns_best_params, runs=30, workers=12)
    print(f"[TAMAMLANDI] Toplam süre: {time.perf_counter() - t0:.1f} sn")


if __name__ == "__main__":
    main()
