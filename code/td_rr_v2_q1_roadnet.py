#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD-TSP v2 — Aşama 2 (Q1) Gerçek Yol Ağı (OpenStreetMap İstanbul Avrupa Yakası),
Çok Aylı/Çok Günlü (Ocak–Şubat 2020 İBB) Değişkenlik, Öngörücü Sınır Koşulu
Regresyonu ve 60 Saniyelik Yakınsama Deneyleri (`S11-A`, `S11-B`, `S11-C`).

Önemli Metodolojik Özellikler:
  1. Sıfır Öklid mesafe yaklaşıklığı: Gerçek yönlü (tek yön / otoyol bağlantısı
     dahil asimetrik) OpenStreetMap İstanbul Avrupa Yakası yol ağı üzerinde
     en kısa serbest-akış yolları ve gerçek yol uzunlukları (metre).
  2. Sıfır sentetik sinüs dalgası ve sıfır yapay genlik çarpanı: Her yol
     segmenti, kendi orta noktasına en yakın İBB Geohash sensörünün doğrudan
     ölçülen 16 saatlik (06:00–22:00) km/saat hızını kullanır; kenar hızı
     tüm rota boyunca uzunluk ağırlıklı harmonik ortalamayla entegre edilir.
  3. Saf nedensel Senkron Kontrol (OSM_Senkron_Kontrol): Her yol segmenti
     kendi gerçek OSM uzunluğunu VE kendi ortalama hız düzeyini (otoyol vs.
     cadde hız farkını) birebir korur; yalnızca saatlik göreli tıkanıklık
     eğrisi şehir ortalamasına hizalanarak mekânsal faz farkı sıfırlanır.
  4. Güçlü Statik Taban Çizgisi (B-): Statik yeniden ekleme ham Öklid mesafesi
     değil, asimetrik ortalama yol seyahat süresini T_stat(u, v) minimize eder;
     dolayısıyla B+ ile B- arasındaki fark %100 saat duyarlılığından gelir.
  5. Çok-Günlü & Alt-Bölgeli Öngörücü Karar Kuralı (S11-B): Ocak–Şubat 2020
     döneminden 36 gerçek günlük/alt-bölgesel OSM örneği üzerinde optimizasyon
     öncesi ölçülebilir asenkroni (Psi) ve tıkanıklık genliği (kappa) ile
     saat-duyarlı ekleme kazancı (Delta%) arasında regresyon ve LOOCV R^2.

Not: Dondurulmuş çekirdek dosyalar (td_rr_v2.py ve PREREGISTRATION_v2_frozen.md)
hiçbir biçimde değiştirilmemiştir.
"""

import json
import math
import os
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import td_rr_v2 as core
import td_rr_v2_real_and_alns as alns_mod

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "instances" / "real_traffic"
OSM_ZIP = REAL_DIR / "Istanbul.osm.shp.zip"
OSM_CACHE = REAL_DIR / "istanbul_eu_osm_graph.npz"
IBB_MULTI_CACHE = REAL_DIR / "ibb_istanbul_2months_daily.npz"

DRIVABLE_TYPES = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
}

ONEWAY_IMPLICIT = {"motorway", "motorway_link", "trunk_link"}

FREEFLOW_KMH = {
    "motorway": 90.0,
    "motorway_link": 60.0,
    "trunk": 75.0,
    "trunk_link": 50.0,
    "primary": 55.0,
    "primary_link": 40.0,
    "secondary": 45.0,
    "secondary_link": 35.0,
    "tertiary": 35.0,
    "tertiary_link": 30.0,
    "unclassified": 28.0,
    "residential": 22.0,
    "living_street": 18.0,
}

# =====================================================================
# 1. GERÇEK OPENSTREETMAP İSTANBUL AVRUPA YAKASI YÖNLÜ YOL AĞI
# =====================================================================

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def load_istanbul_osm_roadnet():
    """
    BBBike Istanbul.osm.shp.zip içindeki roads.shp + roads.dbf dosyalarından
    İstanbul Avrupa Yakası (lon < 28.995, 40.95 <= lat <= 41.20) yönlü motorlu
    taşıt yol ağının en büyük güçlü bağlı bileşenini (SCC) çıkarır ve önbelleğe alır.
    """
    if OSM_CACHE.exists():
        d = np.load(OSM_CACHE)
        return {
            "node_lat": d["node_lat"],
            "node_lon": d["node_lon"],
            "edge_u": d["edge_u"],
            "edge_v": d["edge_v"],
            "edge_len_m": d["edge_len_m"],
            "edge_ff_s": d["edge_ff_s"],
            "edge_mid_lat": d["edge_mid_lat"],
            "edge_mid_lon": d["edge_mid_lon"],
        }

    t0 = time.time()
    print("[OSM] İstanbul Avrupa Yakası OpenStreetMap yol ağı ayrıştırılıyor...")
    with zipfile.ZipFile(OSM_ZIP) as z:
        dbf = z.read("Istanbul-shp/shape/roads.dbf")
        shp = z.read("Istanbul-shp/shape/roads.shp")

    num_rec, hdr_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields = []
    pos = 32
    while dbf[pos] != 0x0D:
        name = dbf[pos : pos + 11].split(b"\x00")[0].decode("ascii", errors="ignore")
        flen = dbf[pos + 16]
        fields.append((name, flen))
        pos += 32

    f_off = {}
    c = 1
    for name, flen in fields:
        f_off[name] = (c, c + flen)
        c += flen
    t0_o, t1_o = f_off["type"]
    o0_o, o1_o = f_off["oneway"]
    m0_o, m1_o = f_off["maxspeed"]

    # DBF özelliklerini oku
    rec_types = []
    rec_oneway = []
    rec_maxspd = []
    off = hdr_len
    for _ in range(num_rec):
        rec = dbf[off : off + rec_len]
        off += rec_len
        if rec[0] == 0x2A:
            rec_types.append("")
            rec_oneway.append(0)
            rec_maxspd.append(0)
            continue
        rtype = rec[t0_o:t1_o].decode("utf-8", errors="ignore").strip()
        ow = 1 if rec[o0_o:o1_o].strip() == b"1" else 0
        ms_raw = rec[m0_o:m1_o].strip()
        try:
            ms = int(ms_raw) if ms_raw else 0
        except ValueError:
            ms = 0
        rec_types.append(rtype)
        rec_oneway.append(ow)
        rec_maxspd.append(ms)

    # SHP polilinelerini oku ve Avrupa Yakası yönlü kenarlarını oluştur
    node_map = {}
    node_lats = []
    node_lons = []

    def get_nid(lat, lon):
        key = (int(round(lat * 100000.0)), int(round(lon * 100000.0)))
        nid = node_map.get(key)
        if nid is None:
            nid = len(node_lats)
            node_map[key] = nid
            node_lats.append(lat)
            node_lons.append(lon)
        return nid

    edge_u = []
    edge_v = []
    edge_len = []
    edge_ff = []
    edge_mlat = []
    edge_mlon = []

    shp_off = 100
    shp_len = len(shp)
    rec_idx = 0
    while shp_off + 8 <= shp_len and rec_idx < num_rec:
        _, content_words = struct.unpack(">II", shp[shp_off : shp_off + 8])
        shp_off += 8
        content_bytes = content_words * 2
        rec_end = shp_off + content_bytes
        rtype = rec_types[rec_idx]
        if rtype in DRIVABLE_TYPES and content_bytes >= 44:
            shape_type = struct.unpack("<I", shp[shp_off : shp_off + 4])[0]
            if shape_type == 3:  # PolyLine
                xmin, ymin, xmax, ymax, n_parts, n_pts = struct.unpack(
                    "<ddddII", shp[shp_off + 4 : shp_off + 44]
                )
                # İstanbul Avrupa Yakası sınır kutusu (Boğaz geçişi hariç tek kıta)
                if xmax < 28.995 and xmin >= 28.10 and ymin >= 40.95 and ymax <= 41.20:
                    parts = struct.unpack(
                        f"<{n_parts}I", shp[shp_off + 44 : shp_off + 44 + 4 * n_parts]
                    )
                    pts_off = shp_off + 44 + 4 * n_parts
                    pts = struct.unpack(f"<{2 * n_pts}d", shp[pts_off : pts_off + 16 * n_pts])
                    ow = rec_oneway[rec_idx] == 1 or (rtype in ONEWAY_IMPLICIT)
                    ff_kmh = FREEFLOW_KMH[rtype]
                    ms = rec_maxspd[rec_idx]
                    if 15 <= ms <= 130:
                        ff_kmh = 0.5 * ff_kmh + 0.5 * float(ms)
                    ff_mps = ff_kmh / 3.6

                    for p_i in range(n_parts):
                        p_start = parts[p_i]
                        p_end = parts[p_i + 1] if p_i + 1 < n_parts else n_pts
                        for j in range(p_start, p_end - 1):
                            lon1, lat1 = pts[2 * j], pts[2 * j + 1]
                            lon2, lat2 = pts[2 * (j + 1)], pts[2 * (j + 1) + 1]
                            if lon1 >= 28.995 or lon2 >= 28.995:
                                continue
                            u = get_nid(lat1, lon1)
                            v = get_nid(lat2, lon2)
                            if u == v:
                                continue
                            dist_m = max(1.0, haversine_m(lat1, lon1, lat2, lon2))
                            t_ff = dist_m / ff_mps
                            mlat = 0.5 * (lat1 + lat2)
                            mlon = 0.5 * (lon1 + lon2)
                            edge_u.append(u)
                            edge_v.append(v)
                            edge_len.append(dist_m)
                            edge_ff.append(t_ff)
                            edge_mlat.append(mlat)
                            edge_mlon.append(mlon)
                            if not ow:
                                edge_u.append(v)
                                edge_v.append(u)
                                edge_len.append(dist_m)
                                edge_ff.append(t_ff)
                                edge_mlat.append(mlat)
                                edge_mlon.append(mlon)
        shp_off = rec_end
        rec_idx += 1

    n_raw = len(node_lats)
    eu_arr = np.asarray(edge_u, dtype=np.int32)
    ev_arr = np.asarray(edge_v, dtype=np.int32)
    el_arr = np.asarray(edge_len, dtype=np.float32)
    ef_arr = np.asarray(edge_ff, dtype=np.float32)
    emlat_arr = np.asarray(edge_mlat, dtype=np.float32)
    emlon_arr = np.asarray(edge_mlon, dtype=np.float32)

    # En büyük güçlü bağlı bileşeni (strongly connected component) al
    adj = sparse.csr_matrix((np.ones(len(eu_arr), dtype=np.int8), (eu_arr, ev_arr)), shape=(n_raw, n_raw))
    n_comp, labels = connected_components(adj, directed=True, connection="strong")
    counts = np.bincount(labels)
    main_c = int(np.argmax(counts))
    keep_nodes = np.where(labels == main_c)[0]
    remap = np.full(n_raw, -1, dtype=np.int32)
    remap[keep_nodes] = np.arange(len(keep_nodes), dtype=np.int32)

    nu = remap[eu_arr]
    nv = remap[ev_arr]
    mask = (nu >= 0) & (nv >= 0)

    # Paralel kenar varsa en hızlı serbest-akış kenarını koru
    nu = nu[mask]
    nv = nv[mask]
    el = el_arr[mask]
    ef = ef_arr[mask]
    emlat = emlat_arr[mask]
    emlon = emlon_arr[mask]

    order = np.argsort(ef)
    nu, nv, el, ef, emlat, emlon = nu[order], nv[order], el[order], ef[order], emlat[order], emlon[order]
    n_scc = len(keep_nodes)
    pair_key = nu.astype(np.int64) * n_scc + nv.astype(np.int64)
    _, uniq_idx = np.unique(pair_key, return_index=True)
    uniq_idx.sort()

    out = {
        "node_lat": np.asarray(node_lats, dtype=np.float64)[keep_nodes],
        "node_lon": np.asarray(node_lons, dtype=np.float64)[keep_nodes],
        "edge_u": nu[uniq_idx],
        "edge_v": nv[uniq_idx],
        "edge_len_m": el[uniq_idx],
        "edge_ff_s": ef[uniq_idx],
        "edge_mid_lat": emlat[uniq_idx],
        "edge_mid_lon": emlon[uniq_idx],
    }
    np.savez_compressed(OSM_CACHE, **out)
    print(
        f"[OSM] Güçlü bağlı Avrupa Yakası yol ağı kaydedildi: "
        f"|V|={n_scc:,} düğüm, |A|={len(out['edge_u']):,} yönlü kenar ({time.time() - t0:.1f}s)"
    )
    return out


# =====================================================================
# 2. ÇOK AYLI / ÇOK GÜNLÜ İBB İSTANBUL (OCAK + ŞUBAT 2020) HIZ VERİSİ
# =====================================================================

def load_ibb_two_months():
    """
    Tam Ocak 2020 ve Şubat 2020 İBB trafik yoğunluk CSV'lerinden Avrupa Yakası
    Geohash sensörlerinin (lon < 28.995, lat < 41.20):
      - 2 aylık hafta içi ortalama 16-saatlik (06:00–22:00) hız matrisini (km/s),
      - 24 ayrı gerçek takvim gününe (16 hafta içi + 8 hafta sonu, Ocak ve Şubat)
        ait günlük 16-saatlik hız matrislerini çıkarır ve önbelleğe alır.
    """
    if IBB_MULTI_CACHE.exists():
        d = np.load(IBB_MULTI_CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    print("[İBB-2AY] Ocak + Şubat 2020 tam İBB trafik verileri işleniyor...")
    dfs = []
    for fname in ["traffic_density_202001.csv", "traffic_density_202002.csv"]:
        p = REAL_DIR / fname
        df = pd.read_csv(
            p,
            usecols=["DATE_TIME", "LATITUDE", "LONGITUDE", "GEOHASH", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"],
        )
        df = df[(df["LONGITUDE"] < 28.995) & (df["LATITUDE"] < 41.20) & (df["AVERAGE_SPEED"] > 2.0)].copy()
        df["dt"] = pd.to_datetime(df["DATE_TIME"], errors="coerce")
        df = df.dropna(subset=["dt"])
        df["date_str"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["dow"] = df["dt"].dt.dayofweek
        df["hour"] = df["dt"].dt.hour
        # 1 Ocak resmi tatilini çıkar
        df = df[df["date_str"] != "2020-01-01"]
        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    # 06:00–21:59 gündüz saatleri (16 saat dilimi)
    day_df = full[(full["hour"] >= 6) & (full["hour"] <= 21)].copy()

    # İki ay boyunca tüm 16 gündüz saatinde kesintisiz gözlenen sensörleri seç
    gh_agg = (
        day_df.groupby("GEOHASH")
        .agg(
            lat=("LATITUDE", "first"),
            lon=("LONGITUDE", "first"),
            n_hours=("hour", "nunique"),
            n_days=("date_str", "nunique"),
            total_veh=("NUMBER_OF_VEHICLES", "sum"),
            mean_spd=("AVERAGE_SPEED", "mean"),
        )
        .reset_index()
    )
    gh_valid = gh_agg[
        (gh_agg["n_hours"] == 16) & (gh_agg["n_days"] >= 45) & (gh_agg["mean_spd"] >= 12.0)
    ].sort_values("total_veh", ascending=False).reset_index(drop=True)

    sensor_ids = gh_valid["GEOHASH"].values
    sensor_set = set(sensor_ids)
    day_df = day_df[day_df["GEOHASH"].isin(sensor_set)].copy()

    # 1) 2 Aylık Hafta İçi Ortalama (N_sens x 16)
    wk_df = day_df[day_df["dow"] < 5]
    piv_wd = (
        wk_df.pivot_table(index="GEOHASH", columns="hour", values="AVERAGE_SPEED", aggfunc="mean")
        .reindex(index=sensor_ids, columns=list(range(6, 22)))
        .interpolate(axis=1)
        .bfill(axis=1)
        .ffill(axis=1)
    )
    V_weekday_mean = piv_wd.values.astype(np.float64)

    # 2) En yüksek veri kapsama sahip 24 ayrı takvim günü (16 hafta içi + 8 hafta sonu, Ocak + Şubat)
    date_cov = (
        day_df.groupby(["date_str", "dow"])
        .agg(n_obs=("AVERAGE_SPEED", "count"), n_sens=("GEOHASH", "nunique"))
        .reset_index()
    )
    date_cov["month"] = date_cov["date_str"].str.slice(0, 7)

    # Ocak ve Şubat'tan dengeli 16 hafta içi (her aydan 8 gün, Pzt-Cum dağılımlı) + 8 hafta sonu (her aydan 4 gün)
    picked_dates = []
    for m_str in ["2020-01", "2020-02"]:
        sub_wd = date_cov[(date_cov["month"] == m_str) & (date_cov["dow"] < 5)].sort_values("date_str")
        # Yüksek kapsamlı günlerden eşit aralıklı 8 hafta içi seç
        sub_wd = sub_wd[sub_wd["n_sens"] >= int(0.85 * len(sensor_ids))]
        idx_w = np.linspace(0, len(sub_wd) - 1, min(8, len(sub_wd))).round().astype(int)
        for r in sub_wd.iloc[idx_w].itertuples():
            picked_dates.append((r.date_str, int(r.dow)))

        sub_we = date_cov[(date_cov["month"] == m_str) & (date_cov["dow"] >= 5)].sort_values("date_str")
        sub_we = sub_we[sub_we["n_sens"] >= int(0.85 * len(sensor_ids))]
        idx_e = np.linspace(0, len(sub_we) - 1, min(4, len(sub_we))).round().astype(int)
        for r in sub_we.iloc[idx_e].itertuples():
            picked_dates.append((r.date_str, int(r.dow)))

    daily_V = np.zeros((len(picked_dates), len(sensor_ids), 16), dtype=np.float64)
    daily_dates = []
    daily_dows = []
    for d_i, (d_str, dow) in enumerate(picked_dates):
        sub_d = day_df[day_df["date_str"] == d_str]
        piv_d = (
            sub_d.pivot_table(index="GEOHASH", columns="hour", values="AVERAGE_SPEED", aggfunc="mean")
            .reindex(index=sensor_ids, columns=list(range(6, 22)))
        )
        # Eksik saat/sensör hücresi varsa önce satır içi doğrusal enterpolasyon, kalan nadir NaN için 2 aylık ortalamayla doldur
        piv_d = piv_d.interpolate(axis=1, limit_direction="both")
        arr = piv_d.values.astype(np.float64)
        nan_mask = np.isnan(arr)
        arr[nan_mask] = V_weekday_mean[nan_mask]
        daily_V[d_i] = np.clip(arr, 5.0, 120.0)
        daily_dates.append(d_str)
        daily_dows.append(dow)

    out = {
        "sensor_ids": sensor_ids,
        "sensor_lat": gh_valid["lat"].values.astype(np.float64),
        "sensor_lon": gh_valid["lon"].values.astype(np.float64),
        "sensor_veh": gh_valid["total_veh"].values.astype(np.float64),
        "V_weekday_mean": np.clip(V_weekday_mean, 5.0, 120.0),
        "daily_V": daily_V,
        "daily_dates": np.asarray(daily_dates),
        "daily_dows": np.asarray(daily_dows, dtype=np.int32),
    }
    np.savez_compressed(IBB_MULTI_CACHE, **out)
    print(
        f"[İBB-2AY] Kaydedildi: N={len(sensor_ids)} Avrupa Yakası sensörü, "
        f"{len(daily_dates)} ayrı takvim günü (Ocak+Şubat 2020) ({time.time() - t0:.1f}s)"
    )
    return out


# =====================================================================
# 3. ASİMETRİK OSM YOL AĞI + GERÇEK IGP SEYAHAT SÜRESİ MATRİSİ KURUCU
# =====================================================================

def compute_network_phase_diagnostics(V_node_16):
    """
    Optimizasyon öncesi tamamen gözlemlenebilir (sıfır sızıntı) trafik ağı faz
    ve tıkanıklık göstergelerini hesaplar:
      - psi_async: 1 - ortalama çiftler arası saatlik hız profili Pearson korelasyonu
      - phi_peak_hr: çiftler arası ortalama zirve saati farkı (saat)
      - kappa_amp: ortalama (v_max / v_min - 1) tıkanıklık genliği
      - psi_x_kappa: asenkroni × genlik bileşik etkileşim indeksi
      - pct_morning / pct_evening: sabah (06-11) ve akşam (15-22) zirve oranları
    """
    N = V_node_16.shape[0]
    # 1) Çiftler arası Pearson korelasyon uzaklığı (1 - r)
    V_c = V_node_16 - np.mean(V_node_16, axis=1, keepdims=True)
    norms = np.linalg.norm(V_c, axis=1, keepdims=True)
    V_n = V_c / np.maximum(norms, 1e-9)
    corr_mat = np.clip(V_n @ V_n.T, -1.0, 1.0)
    iu = np.triu_indices(N, k=1)
    psi_async = float(1.0 - np.mean(corr_mat[iu]))

    # 2) Zirve tıkanıklık saati farkı
    h_min = (6 + np.argmin(V_node_16, axis=1)).astype(np.float64)
    diff_h = np.abs(h_min[:, None] - h_min[None, :])
    phi_peak_hr = float(np.mean(diff_h[iu]))

    # 3) Tıkanıklık genliği (v_max / v_min - 1)
    v_max = np.max(V_node_16, axis=1)
    v_min = np.min(V_node_16, axis=1)
    kappa_amp = float(np.mean(v_max / np.maximum(v_min, 5.0) - 1.0))

    # 4) Ağırlıklı hız varyasyon katsayısı
    cv_speed = float(np.mean(np.std(V_node_16, axis=1) / np.maximum(np.mean(V_node_16, axis=1), 1.0)))

    return {
        "psi_async": round(psi_async, 4),
        "phi_peak_hr": round(phi_peak_hr, 3),
        "kappa_amp": round(kappa_amp, 4),
        "psi_x_kappa": round(psi_async * kappa_amp, 4),
        "cv_speed": round(cv_speed, 4),
        "pct_morning": round(float(np.mean(h_min < 11.0) * 100.0), 1),
        "pct_evening": round(float(np.mean(h_min >= 15.0) * 100.0), 1),
    }


def make_synchronous_speed_table(V_sens_16):
    """
    Saf nedensel Senkron Kontrol hız tablosu:
    Her sensör kendi ortalama hız düzeyini (otoyol vs. şehir içi farkını) korur;
    yalnızca saatlik göreli hız eğrisi r_s(k) = V_s(k)/mean(V_s), şehir ortalaması
    göreli eğri r_bar(k) ile değiştirilir (s_u == 0).
    """
    v_mean = np.mean(V_sens_16, axis=1, keepdims=True)
    rel = V_sens_16 / np.maximum(v_mean, 1.0)
    rel_bar = np.mean(rel, axis=0, keepdims=True)
    return np.clip(v_mean * rel_bar, 5.0, 120.0)


def precompute_osm_road_mapping(osm, ibb):
    """
    Her yönlü OSM yol kenarını orta noktasından en yakın İBB Geohash sensörüne
    eşler (cKDTree) ve CSR en kısa yol matrisini hazırlar.
    """
    lat0 = float(np.mean(ibb["sensor_lat"]))
    cos_lat = math.cos(math.radians(lat0))

    sens_xy = np.column_stack(
        [(ibb["sensor_lon"] - 28.8) * 111320.0 * cos_lat, (ibb["sensor_lat"] - 41.0) * 111320.0]
    )
    tree_sens = cKDTree(sens_xy)

    edge_xy = np.column_stack(
        [(osm["edge_mid_lon"] - 28.8) * 111320.0 * cos_lat, (osm["edge_mid_lat"] - 41.0) * 111320.0]
    )
    edge_sens_dist_m, edge_sens_idx = tree_sens.query(edge_xy, k=1)

    n_v = len(osm["node_lat"])
    eu = osm["edge_u"]
    ev = osm["edge_v"]
    eff = osm["edge_ff_s"].astype(np.float64)
    elen = osm["edge_len_m"].astype(np.float64)

    # Kenar arama dizini (u, v) -> kenar indisi
    csr_ff = sparse.csr_matrix((eff, (eu, ev)), shape=(n_v, n_v))
    csr_eid = sparse.csr_matrix((np.arange(1, len(eu) + 1, dtype=np.int32), (eu, ev)), shape=(n_v, n_v))

    # İBB sensörlerini en yakın OSM yol düğümüne eşle
    node_xy = np.column_stack(
        [(osm["node_lon"] - 28.8) * 111320.0 * cos_lat, (osm["node_lat"] - 41.0) * 111320.0]
    )
    tree_osm = cKDTree(node_xy)
    snap_dist_m, sens_osm_node = tree_osm.query(sens_xy, k=1)

    return {
        "csr_ff": csr_ff,
        "csr_eid": csr_eid,
        "edge_len_m": elen,
        "edge_sens_idx": edge_sens_idx.astype(np.int32),
        "edge_sens_dist_m": edge_sens_dist_m.astype(np.float32),
        "sens_osm_node": sens_osm_node.astype(np.int32),
        "sens_snap_dist_m": snap_dist_m.astype(np.float32),
        "sens_xy": sens_xy,
    }


def select_sensor_subset(ibb, mapping, n_nodes, region_mask=None, min_sep_m=300.0):
    """
    Belirtilen bölgedeki İBB sensörlerinden en az min_sep_m aralıklı, farklı
    OSM yol düğümlerine eşleşmiş n_nodes adet müşteri durağı seçer.
    """
    n_all = len(ibb["sensor_ids"])
    if region_mask is None:
        cand_idx = np.arange(n_all)
    else:
        cand_idx = np.where(region_mask)[0]

    # Yüksek trafikten başlayarak mekânsal ayrık düğümler seç
    xy = mapping["sens_xy"]
    osm_nodes = mapping["sens_osm_node"]
    used_osm = set()
    keep = []
    for idx in cand_idx:
        on = int(osm_nodes[idx])
        if on in used_osm:
            continue
        if len(keep) == 0 or min(
            math.hypot(xy[idx, 0] - xy[j, 0], xy[idx, 1] - xy[j, 1]) for j in keep
        ) >= min_sep_m:
            keep.append(int(idx))
            used_osm.add(on)

    if len(keep) < n_nodes:
        # Gerekirse min_sep_m gevşet
        for idx in cand_idx:
            on = int(osm_nodes[idx])
            if on in used_osm:
                continue
            keep.append(int(idx))
            used_osm.add(on)
            if len(keep) >= n_nodes:
                break

    keep = np.asarray(keep, dtype=np.int32)
    cx = float(np.mean(xy[keep, 0]))
    cy = float(np.mean(xy[keep, 1]))
    ang = np.arctan2(xy[keep, 1] - cy, xy[keep, 0] - cx)
    rad = np.hypot(xy[keep, 0] - cx, xy[keep, 1] - cy)
    sort_key = np.floor((ang + np.pi) / (2.0 * np.pi) * 12.0) * 1e6 + rad
    order = np.argsort(sort_key)
    keep = keep[order]
    pick = np.linspace(0, len(keep) - 1, n_nodes).round().astype(int)
    return keep[pick]


@njit(nogil=True, cache=False)
def _lookup_eid_njit(a, b, indptr, indices, data):
    lo = indptr[a]
    hi = indptr[a + 1] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        col = indices[mid]
        if col == b:
            return data[mid] - 1
        elif col < b:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(nogil=True, cache=False)
def _compute_d_road_njit(osm_targets, preds, indptr, indices, data, elen):
    n = osm_targets.shape[0]
    D_road = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        src = osm_targets[i]
        for j in range(n):
            if i == j:
                continue
            cur = osm_targets[j]
            tot_m = 0.0
            while cur != src and cur >= 0:
                prv = preds[i, cur]
                if prv < 0:
                    break
                eid = _lookup_eid_njit(prv, cur, indptr, indices, data)
                if eid >= 0:
                    tot_m += elen[eid]
                cur = prv
            D_road[i, j] = tot_m if tot_m > 1.0 else 1.0
    return D_road


@njit(nogil=True, cache=False)
def _integrate_paths_njit(osm_targets, preds, indptr, indices, data, elen, esens, V_mps, D_road):
    n = osm_targets.shape[0]
    V_path = np.ones((n, n, 16), dtype=np.float64)
    T_stat = np.zeros((n, n), dtype=np.float64)
    t_hr = np.empty(16, dtype=np.float64)
    for i in range(n):
        src = osm_targets[i]
        for j in range(n):
            if i == j:
                continue
            for k in range(16):
                t_hr[k] = 0.0
            cur = osm_targets[j]
            while cur != src and cur >= 0:
                prv = preds[i, cur]
                if prv < 0:
                    break
                eid = _lookup_eid_njit(prv, cur, indptr, indices, data)
                if eid >= 0:
                    dm = elen[eid]
                    si = esens[eid]
                    for k in range(16):
                        t_hr[k] += dm / V_mps[si, k]
                cur = prv
            dm_tot = D_road[i, j]
            sum_t = 0.0
            for k in range(16):
                tk = t_hr[k] if t_hr[k] > 1e-6 else dm_tot / 10.0
                V_path[i, j, k] = dm_tot / tk
                sum_t += tk
            T_stat[i, j] = sum_t / 16.0
    return V_path, T_stat


def extract_shortest_paths_edge_lists(mapping, osm_targets):
    """
    Verilen n adet OSM düğümü arasındaki tüm (u, v) yönlü en kısa yolların
    öncül ağacını (preds) ve gerçek yol mesafelerini (D_road, metre) Numba-JIT
    ile tek seferde hesaplar.
    """
    osm_targets = np.ascontiguousarray(osm_targets, dtype=np.int32)
    csr_ff = mapping["csr_ff"]
    csr_eid = mapping["csr_eid"]
    _, preds = dijkstra(csr_ff, directed=True, indices=osm_targets, return_predecessors=True)
    preds = np.ascontiguousarray(preds, dtype=np.int32)
    D_road = _compute_d_road_njit(
        osm_targets,
        preds,
        csr_eid.indptr,
        csr_eid.indices,
        csr_eid.data,
        mapping["edge_len_m"],
    )
    path_ctx = (osm_targets, preds, csr_eid.indptr, csr_eid.indices, csr_eid.data, mapping["edge_len_m"], mapping["edge_sens_idx"])
    return D_road, path_ctx, None


def build_path_speed_tensor(D_road, path_ctx, _unused, V_sens_16_kmh):
    """
    Her yönlü (u, v) en kısa yolu boyunca her gündüz saat diliminde (06:00–22:00)
    uzunluk ağırlıklı harmonik ortalama hızı V_path[u, v, k] (m/s) ve statik
    ortalama seyahat süresini T_stat[u, v] (saniye) Numba-JIT ile hesaplar.
    """
    osm_targets, preds, indptr, indices, data, elen, esens = path_ctx
    V_mps = np.ascontiguousarray(V_sens_16_kmh / 3.6, dtype=np.float64)
    V_path, T_stat = _integrate_paths_njit(osm_targets, preds, indptr, indices, data, elen, esens, V_mps, D_road)
    return np.ascontiguousarray(V_path), np.ascontiguousarray(T_stat)


# =====================================================================
# 4. ASİMETRİK YOL AĞI FIFO IGP ÇÖZÜCÜLERİ (NUMBA-JIT)
# =====================================================================

@njit(nogil=True, cache=False)
def osm_edge_tt(u, v, t0, D_road, V_path, L_slice):
    """
    Yönlü asimetrik OSM yol ağı üzerinde Ichoua vd. (2003) parçalı-sabit
    saatlik hız (m/s, Z=16 gündüz saati, L_slice=3600 sn) integrasyonu.
    Katı FIFO özelliğini analitik olarak sağlar.
    """
    rem = D_road[u, v]
    if rem <= 1e-9:
        return 0.0
    nz = V_path.shape[2]
    inv_L = 1.0 / L_slice
    k = int(math.floor(t0 * inv_L))
    if k < 0:
        k = 0
    t = t0
    t_end = (k + 1) * L_slice
    for _ in range(96):
        idx = k % nz
        spd = V_path[u, v, idx]
        dt_avail = t_end - t
        dist_can = spd * dt_avail
        if dist_can >= rem - 1e-9:
            return (t + rem / spd) - t0
        rem -= dist_can
        t = t_end
        k += 1
        t_end += L_slice
    return (t + rem / 10.0) - t0


@njit(nogil=True, cache=False)
def osm_tour_total_time(tour, D_road, V_path, L_slice, t_serv):
    """Toplam vardiya süresi (sürüş + sabit müşteri servis süresi)."""
    n = tour.shape[0]
    t = 0.0
    for i in range(n):
        u = tour[i]
        v = tour[i + 1] if i + 1 < n else tour[0]
        t += osm_edge_tt(u, v, t, D_road, V_path, L_slice)
        if i + 1 < n:
            t += t_serv
    return t


@njit(nogil=True, cache=False)
def osm_tour_drive_time(tour, D_road, V_path, L_slice, t_serv):
    """Sabit (n-1)*t_serv hariç saf sürüş süresi (saniye)."""
    n = tour.shape[0]
    return osm_tour_total_time(tour, D_road, V_path, L_slice, t_serv) - (n - 1) * t_serv


@njit(nogil=True, cache=False)
def osm_verify_fifo(D_road, V_path, L_slice, n_checks=2000):
    n = D_road.shape[0]
    np.random.seed(42)
    for _ in range(n_checks):
        u = np.random.randint(0, n)
        v = np.random.randint(0, n)
        if u == v:
            continue
        t1 = np.random.random() * 14.0 * L_slice
        t2 = t1 + np.random.random() * 2.0 * L_slice + 1e-3
        a1 = t1 + osm_edge_tt(u, v, t1, D_road, V_path, L_slice)
        a2 = t2 + osm_edge_tt(u, v, t2, D_road, V_path, L_slice)
        if a2 < a1 - 1e-9:
            return False
    return True


@njit(nogil=True, cache=False)
def osm_build_cand_lists(T_stat, K_cand, K_rad):
    """Asimetrik T_stat üzerinden simetrileştirilmiş en yakın komşuluk listeleri."""
    n = T_stat.shape[0]
    kc = min(K_cand, n - 1)
    kr = min(K_rad, n - 1)
    cand_list = np.empty((n, kc), dtype=np.int32)
    rad_list = np.empty((n, kr), dtype=np.int32)
    sym = np.empty(n, dtype=np.float64)
    for u in range(n):
        for v in range(n):
            if u == v:
                sym[v] = 1e30
            else:
                sym[v] = 0.5 * (T_stat[u, v] + T_stat[v, u])
        ord_v = np.argsort(sym)
        for j in range(kc):
            cand_list[u, j] = ord_v[j]
        for j in range(kr):
            rad_list[u, j] = ord_v[j]
    return cand_list, rad_list


@njit(nogil=True, cache=False)
def osm_td_nn_tour(D_road, V_path, L_slice, t_serv):
    n = D_road.shape[0]
    vis = np.zeros(n, dtype=np.uint8)
    tour = np.empty(n, dtype=np.int32)
    tour[0] = 0
    vis[0] = 1
    t = 0.0
    for step in range(1, n):
        u = tour[step - 1]
        best_v = -1
        best_dt = 1e30
        for v in range(1, n):
            if vis[v] == 0:
                dt = osm_edge_tt(u, v, t, D_road, V_path, L_slice)
                if dt < best_dt:
                    best_dt = dt
                    best_v = v
        tour[step] = best_v
        vis[best_v] = 1
        t += best_dt + t_serv
    return tour


@njit(nogil=True, cache=False)
def osm_held_karp_exact(D_road, V_path, L_slice, t_serv):
    """
    n <= 20 için yönlü asimetrik OSM yol ağında kesin global TD-ATSP optimumu.
    Dönüş: saf sürüş süresi (saniye).
    """
    n = D_road.shape[0]
    m = n - 1
    n_masks = 1 << m
    INF = 1e30
    dp = np.full((n_masks, m), INF, dtype=np.float64)
    for i in range(m):
        dp[1 << i, i] = osm_edge_tt(0, i + 1, 0.0, D_road, V_path, L_slice) + t_serv
    for mask in range(1, n_masks):
        for i in range(m):
            if (mask & (1 << i)) == 0:
                continue
            t_cur = dp[mask, i]
            if t_cur >= INF * 0.5:
                continue
            rem = (~mask) & (n_masks - 1)
            while rem:
                lsb = rem & (-rem)
                j = 0
                tmp = lsb
                while tmp > 1:
                    tmp >>= 1
                    j += 1
                nmask = mask | lsb
                arr = t_cur + osm_edge_tt(i + 1, j + 1, t_cur, D_road, V_path, L_slice) + t_serv
                if arr < dp[nmask, j]:
                    dp[nmask, j] = arr
                rem ^= lsb
    full_mask = n_masks - 1
    best_tot = INF
    for i in range(m):
        t_cur = dp[full_mask, i]
        if t_cur < INF * 0.5:
            tot = t_cur + osm_edge_tt(i + 1, 0, t_cur, D_road, V_path, L_slice)
            if tot < best_tot:
                best_tot = tot
    return best_tot - (n - 1) * t_serv


@njit(nogil=True, cache=False)
def osm_eval_linked(cn, D_road, V_path, L_slice, t_serv, arr_out, dt_out):
    n = cn.shape[0]
    t = 0.0
    u = 0
    for step in range(n):
        v = cn[u]
        arr_out[u] = t
        dt = osm_edge_tt(u, v, t, D_road, V_path, L_slice)
        dt_out[u] = dt
        t += dt
        if step + 1 < n:
            t += t_serv
        u = v
    return t


@njit(nogil=True, cache=False)
def osm_compute_tension(cn, cp, arr, dt_edge, D_road, V_path, L_slice, t_serv, T_stat, cand_list, tension):
    n = cn.shape[0]
    for u in range(n):
        p = cp[u]
        s = cn[u]
        dt_skip = osm_edge_tt(p, s, arr[p], D_road, V_path, L_slice)
        detour = dt_edge[p] + dt_edge[u] - dt_skip
        if detour < 0.0:
            detour = 0.0
        scale = 0.5 * (T_stat[u, cand_list[u, 0]] + T_stat[u, cand_list[u, 1]]) + 1.0
        tension[u] = (detour + 0.25 * (dt_edge[p] + dt_edge[u])) / scale


@njit(nogil=True, cache=False)
def osm_solve_rr(
    D_road, V_path, T_stat, L_slice, t_serv, cand_list, rad_list,
    ruin_mode, td_recreate, mmax, dev0, seed, time_budget, t_end_perf
):
    """
    Yönlü asimetrik OSM yol ağında 3x2 R&R çözücüsü.
      - td_recreate == 0 (B-): Asimetrik statik ortalama yol süresini T_stat(a,c)+T_stat(c,b)-T_stat(a,b) minimize eder.
      - td_recreate == 1 (B+): Saat-duyarlı asimetrik IGP süresini tau(a,c,t_a)+tau(c,b,t_a+tau_ac+t_serv)-w_dt[a] minimize eder.
    """
    np.random.seed(seed)
    n = D_road.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]
    t0_tour = osm_td_nn_tour(D_road, V_path, L_slice, t_serv)

    cn = np.empty(n, dtype=np.int32)
    cp = np.empty(n, dtype=np.int32)
    for i in range(n):
        u = t0_tour[i]
        v = t0_tour[i + 1] if i + 1 < n else t0_tour[0]
        cn[u] = v
        cp[v] = u

    arr = np.empty(n, dtype=np.float64)
    dt_edge = np.empty(n, dtype=np.float64)
    cur_tot = osm_eval_linked(cn, D_road, V_path, L_slice, t_serv, arr, dt_edge)

    best_cn = cn.copy()
    best_tot = cur_tot

    wn = np.empty(n, dtype=np.int32)
    wp = np.empty(n, dtype=np.int32)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    rem = np.empty(n, dtype=np.int32)
    tension = np.empty(n, dtype=np.float64)
    edge_seen = np.zeros(n, dtype=np.int32)
    stamp = 0

    if ruin_mode == 2:
        osm_compute_tension(cn, cp, arr, dt_edge, D_road, V_path, L_slice, t_serv, T_stat, cand_list, tension)

    # En düşük saatlik süre alt sınırı (ön-filtre için)
    T_min_lb = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                vmax = 1.0
                for kk in range(V_path.shape[2]):
                    if V_path[i, j, kk] > vmax:
                        vmax = V_path[i, j, kk]
                T_min_lb[i, j] = D_road[i, j] / vmax

    m_cap = min(mmax, n - 3)
    if m_cap < 2:
        m_cap = 2
    iters = 0
    t_start = t_end_perf - time_budget

    while True:
        if (iters & 31) == 0:
            now = core.now()
            if now >= t_end_perf:
                break
            prog = (now - t_start) / time_budget
            if prog < 0.0:
                prog = 0.0
            elif prog > 1.0:
                prog = 1.0
            # Saf sürüş süresi üzerinden eşik hesabı
            best_drv = best_tot - (n - 1) * t_serv
            thresh_tot = best_tot + best_drv * dev0 * (1.0 - prog)
        iters += 1

        m = np.random.randint(2, m_cap + 1)
        if ruin_mode == 0:
            c0 = np.random.randint(0, n)
        elif ruin_mode == 1:
            c0 = np.random.randint(0, n)
        else:
            if np.random.random() < 0.08:
                c0 = np.random.randint(0, n)
            else:
                c0 = np.random.randint(0, n)
                bw = tension[c0]
                for _ in range(11):
                    cand = np.random.randint(0, n)
                    if tension[cand] > bw:
                        bw = tension[cand]
                        c0 = cand

        old_p0 = cp[c0]
        old_s0 = cn[c0]
        removed[c0] = 1
        rem[0] = c0
        count = 1

        if ruin_mode == 0:
            while count < m:
                u = np.random.randint(0, n)
                if removed[u] == 0:
                    removed[u] = 1
                    rem[count] = u
                    count += 1
        elif ruin_mode == 1:
            for j in range(KR):
                if count >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[count] = v
                    count += 1
            while count < m:
                u = np.random.randint(0, n)
                if removed[u] == 0:
                    removed[u] = 1
                    rem[count] = u
                    count += 1
        else:
            if m >= 4 and np.random.random() < 0.25:
                v1 = cn[c0]
                if removed[v1] == 0 and count < m:
                    removed[v1] = 1
                    rem[count] = v1
                    count += 1
                v2 = cp[c0]
                if removed[v2] == 0 and count < m:
                    removed[v2] = 1
                    rem[count] = v2
                    count += 1
            w0 = tension[c0]
            near_quota = (2 * m) // 3
            for j in range(KR):
                if count >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    if count < near_quota or tension[v] >= 0.5 * w0 or np.random.random() < 0.5:
                        removed[v] = 1
                        rem[count] = v
                        count += 1
            while count < m:
                u = np.random.randint(0, n)
                if removed[u] == 0:
                    removed[u] = 1
                    rem[count] = u
                    count += 1

        # Kısmi tur oluştur (td_rr_v2.py satır 509-516 ile birebir aynı: w_arr tam tur saatini korur, yalnızca köprülenen m kenar w_dt[p] güncellenir!)
        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr[i]
            w_dt[i] = dt_edge[i]
        for idx in range(count):
            u = rem[idx]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            if td_recreate == 1:
                w_dt[p] = osm_edge_tt(p, s, w_arr[p], D_road, V_path, L_slice)

        # Karıştır
        for i in range(count - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            tmp = rem[i]
            rem[i] = rem[j]
            rem[j] = tmp

        forbid_c0_old = np.random.random() < 0.50

        for idx in range(count):
            c = rem[idx]
            stamp += 1
            if stamp > 2000000000:
                edge_seen[:] = 0
                stamp = 1
            best_d = 1e30
            ba = -1
            bb = -1
            best_tc = 0.0
            best_dt_ac = 0.0
            best_dt_cb = 0.0

            for j in range(K):
                nb = cand_list[c, j]
                if removed[nb] == 1:
                    continue
                # İki komşu kenar: (nb -> wn[nb]) ve (wp[nb] -> nb)
                for side in range(2):
                    if side == 0:
                        a = nb
                        b = wn[nb]
                    else:
                        a = wp[nb]
                        b = nb
                    if edge_seen[a] == stamp:
                        continue
                    edge_seen[a] = stamp
                    if forbid_c0_old and c == c0 and a == old_p0 and b == old_s0:
                        continue
                    if td_recreate == 0:
                        d_val = T_stat[a, c] + T_stat[c, b] - T_stat[a, b]
                        if d_val < best_d:
                            best_d = d_val
                            ba = a
                            bb = b
                    else:
                        if (T_min_lb[a, c] + T_min_lb[c, b] - w_dt[a]) >= best_d:
                            continue
                        ta = w_arr[a]
                        dt_ac = osm_edge_tt(a, c, ta, D_road, V_path, L_slice)
                        tc = ta + dt_ac + t_serv
                        dt_cb = osm_edge_tt(c, b, tc, D_road, V_path, L_slice)
                        d_val = dt_ac + dt_cb - w_dt[a]
                        if d_val < best_d:
                            best_d = d_val
                            ba = a
                            bb = b
                            best_tc = tc
                            best_dt_ac = dt_ac
                            best_dt_cb = dt_cb

            if ba == -1:
                for a in range(n):
                    if removed[a] == 0:
                        ba = a
                        bb = wn[a]
                        if td_recreate == 1:
                            ta = w_arr[a]
                            best_dt_ac = osm_edge_tt(a, c, ta, D_road, V_path, L_slice)
                            best_tc = ta + best_dt_ac + t_serv
                            best_dt_cb = osm_edge_tt(c, bb, best_tc, D_road, V_path, L_slice)
                        break

            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            removed[c] = 0
            if td_recreate == 1:
                w_arr[c] = best_tc
                w_dt[ba] = best_dt_ac
                w_dt[c] = best_dt_cb

        cand_tot = osm_eval_linked(wn, D_road, V_path, L_slice, t_serv, w_arr, w_dt)
        if cand_tot < best_tot - 1e-9:
            best_tot = cand_tot
            for i in range(n):
                best_cn[i] = wn[i]
            best_drv = best_tot - (n - 1) * t_serv
            thresh_tot = best_tot + best_drv * dev0 * (1.0 - prog)
        if cand_tot <= thresh_tot:
            cur_tot = cand_tot
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
                arr[i] = w_arr[i]
                dt_edge[i] = w_dt[i]
            if ruin_mode == 2:
                osm_compute_tension(cn, cp, arr, dt_edge, D_road, V_path, L_slice, t_serv, T_stat, cand_list, tension)

    return best_tot - (n - 1) * t_serv, iters


@njit(nogil=True, cache=False)
def osm_eval_node_best2(c, K, cand_list, removed, wp, wn, w_arr, w_dt, D_road, V_path, T_min_lb, L_slice, t_serv, edge_seen, stamp):
    best_d = 1e30
    second_d = 1e30
    ba, bb = -1, -1
    best_tc = 0.0
    best_dt_ac = 0.0
    best_dt_cb = 0.0

    for j in range(K):
        nb = cand_list[c, j]
        if removed[nb] == 1:
            continue
        for side in range(2):
            a = nb if side == 0 else wp[nb]
            b = wn[nb] if side == 0 else nb
            if edge_seen[a] == stamp:
                continue
            edge_seen[a] = stamp
            if (T_min_lb[a, c] + T_min_lb[c, b] - w_dt[a]) >= second_d:
                continue
            ta = w_arr[a]
            dt_ac = osm_edge_tt(a, c, ta, D_road, V_path, L_slice)
            tc = ta + dt_ac + t_serv
            dt_cb = osm_edge_tt(c, b, tc, D_road, V_path, L_slice)
            d_val = dt_ac + dt_cb - w_dt[a]
            if d_val < best_d:
                second_d = best_d
                best_d = d_val
                ba = a
                bb = b
                best_tc = tc
                best_dt_ac = dt_ac
                best_dt_cb = dt_cb
            elif d_val < second_d:
                second_d = d_val
    return best_d, second_d, ba, bb, best_tc, best_dt_ac, best_dt_cb


@njit(nogil=True, cache=False)
def osm_solve_alns_td(
    D_road, V_path, T_stat, L_slice, t_serv, cand_list, rad_list,
    mmax, dev0, seed, time_budget, t_end_perf
):
    """
    Yönlü asimetrik OSM yol ağı üzerinde modern ALNS-TD:
      4 yıkım (Rastgele, Shaw/Radyal, SISR Dizgi, Worst-Delay)
      2 saat-duyarlı onarım (Karıştırılmış Açgözlü TD, Turnuva Regret-2 TD)
      Ropke & Pisinger (2006) adaptif rulet tekerleği (33 / 9 / 3).
    """
    np.random.seed(seed)
    n = D_road.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]

    t0_tour = osm_td_nn_tour(D_road, V_path, L_slice, t_serv)
    cn = np.empty(n, dtype=np.int32)
    cp = np.empty(n, dtype=np.int32)
    for i in range(n):
        u = t0_tour[i]
        v = t0_tour[i + 1] if i + 1 < n else t0_tour[0]
        cn[u] = v
        cp[v] = u

    arr = np.empty(n, dtype=np.float64)
    dt_edge = np.empty(n, dtype=np.float64)
    cur_tot = osm_eval_linked(cn, D_road, V_path, L_slice, t_serv, arr, dt_edge)
    best_tot = cur_tot

    wn = np.empty(n, dtype=np.int32)
    wp = np.empty(n, dtype=np.int32)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    rem = np.empty(n, dtype=np.int32)
    edge_seen = np.zeros(n, dtype=np.int32)
    stamp = 0

    T_min_lb = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                vmax = 1.0
                for kk in range(V_path.shape[2]):
                    if V_path[i, j, kk] > vmax:
                        vmax = V_path[i, j, kk]
                T_min_lb[i, j] = D_road[i, j] / vmax

    w_dest = np.ones(4, dtype=np.float64)
    s_dest = np.zeros(4, dtype=np.float64)
    u_dest = np.zeros(4, dtype=np.float64)
    w_rep = np.ones(2, dtype=np.float64)
    s_rep = np.zeros(2, dtype=np.float64)
    u_rep = np.zeros(2, dtype=np.float64)

    m_cap = min(mmax, n - 3)
    if m_cap < 2:
        m_cap = 2
    iters = 0
    t_start = t_end_perf - time_budget
    prog = 0.0
    thresh_tot = best_tot + (best_tot - (n - 1) * t_serv) * dev0

    while True:
        if (iters & 31) == 0:
            now = core.now()
            if now >= t_end_perf:
                break
            prog = (now - t_start) / time_budget
            if prog < 0.0:
                prog = 0.0
            elif prog > 1.0:
                prog = 1.0
            best_drv = best_tot - (n - 1) * t_serv
            thresh_tot = best_tot + best_drv * dev0 * (1.0 - prog)
        if iters > 0 and (iters % 100) == 0:
            for k_op in range(4):
                if u_dest[k_op] > 0.0:
                    w_dest[k_op] = 0.8 * w_dest[k_op] + 0.2 * (s_dest[k_op] / u_dest[k_op])
                    if w_dest[k_op] < 0.15:
                        w_dest[k_op] = 0.15
                s_dest[k_op] = 0.0
                u_dest[k_op] = 0.0
            for k_op in range(2):
                if u_rep[k_op] > 0.0:
                    w_rep[k_op] = 0.8 * w_rep[k_op] + 0.2 * (s_rep[k_op] / u_rep[k_op])
                    if w_rep[k_op] < 0.15:
                        w_rep[k_op] = 0.15
                s_rep[k_op] = 0.0
                u_rep[k_op] = 0.0
        iters += 1

        # Rulet seçimi
        r = np.random.random() * (w_dest[0] + w_dest[1] + w_dest[2] + w_dest[3])
        d_op = 3
        acc_w = 0.0
        for k_op in range(4):
            acc_w += w_dest[k_op]
            if r <= acc_w:
                d_op = k_op
                break
        r2 = np.random.random() * (w_rep[0] + w_rep[1])
        r_op = 0 if r2 <= w_rep[0] else 1
        u_dest[d_op] += 1.0
        u_rep[r_op] += 1.0

        m = np.random.randint(2, m_cap + 1)
        count = 0
        if d_op == 0:
            while count < m:
                u = np.random.randint(0, n)
                if removed[u] == 0:
                    removed[u] = 1
                    rem[count] = u
                    count += 1
        elif d_op == 1:
            c0 = np.random.randint(0, n)
            removed[c0] = 1
            rem[0] = c0
            count = 1
            for j in range(KR):
                if count >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[count] = v
                    count += 1
            while count < m:
                u = np.random.randint(0, n)
                if removed[u] == 0:
                    removed[u] = 1
                    rem[count] = u
                    count += 1
        elif d_op == 2:
            count = alns_mod.destroy_string_sisr(cn, cp, rad_list, removed, rem, m, n)
        else:
            # Worst-Delay: dt_edge[u] - T_min_lb[u, cn[u]]
            while count < m:
                best_u = -1
                best_val = -1e18
                for _ in range(8):
                    u = np.random.randint(0, n)
                    if removed[u] == 0:
                        val = dt_edge[u] - T_min_lb[u, cn[u]]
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

        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr[i]
            w_dt[i] = dt_edge[i]
        for idx in range(count):
            u = rem[idx]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            w_dt[p] = osm_edge_tt(p, s, w_arr[p], D_road, V_path, L_slice)

        # Onarım
        if r_op == 0:
            for i in range(count - 1, 0, -1):
                j = np.random.randint(0, i + 1)
                tmp = rem[i]
                rem[i] = rem[j]
                rem[j] = tmp
            for idx in range(count):
                c = rem[idx]
                stamp += 1
                if stamp > 2000000000:
                    edge_seen[:] = 0
                    stamp = 1
                _, _, ba, bb, best_tc, best_dt_ac, best_dt_cb = osm_eval_node_best2(
                    c, K, cand_list, removed, wp, wn, w_arr, w_dt, D_road, V_path, T_min_lb, L_slice, t_serv, edge_seen, stamp
                )
                if ba == -1:
                    for a in range(n):
                        if removed[a] == 0:
                            ba = a
                            bb = wn[a]
                            ta = w_arr[a]
                            best_dt_ac = osm_edge_tt(a, c, ta, D_road, V_path, L_slice)
                            best_tc = ta + best_dt_ac + t_serv
                            best_dt_cb = osm_edge_tt(c, bb, best_tc, D_road, V_path, L_slice)
                            break
                wn[ba] = c
                wp[c] = ba
                wn[c] = bb
                wp[bb] = c
                removed[c] = 0
                w_arr[c] = best_tc
                w_dt[ba] = best_dt_ac
                w_dt[c] = best_dt_cb
        else:
            # Turnuva Regret-2 (Ropke & Pisinger, 2006)
            rem_left = count
            while rem_left > 0:
                best_pos = 0
                best_reg = -1e30
                pick_ba, pick_bb = -1, -1
                pick_tc, pick_dac, pick_dcb = 0.0, 0.0, 0.0
                t_sz = rem_left if rem_left <= 6 else 6
                for ti in range(t_sz):
                    pos = ti if rem_left <= 6 else np.random.randint(0, rem_left)
                    c = rem[pos]
                    stamp += 1
                    if stamp > 2000000000:
                        edge_seen[:] = 0
                        stamp = 1
                    b1, b2, ba, bb, btc, bdac, bdcb = osm_eval_node_best2(
                        c, K, cand_list, removed, wp, wn, w_arr, w_dt, D_road, V_path, T_min_lb, L_slice, t_serv, edge_seen, stamp
                    )
                    reg = (b2 - b1) if b2 < 1e20 else 1e12
                    if reg > best_reg:
                        best_reg = reg
                        best_pos = pos
                        pick_ba, pick_bb = ba, bb
                        pick_tc, pick_dac, pick_dcb = btc, bdac, bdcb
                c = rem[best_pos]
                rem[best_pos] = rem[rem_left - 1]
                rem_left -= 1
                if pick_ba == -1:
                    for a in range(n):
                        if removed[a] == 0:
                            pick_ba = a
                            pick_bb = wn[a]
                            ta = w_arr[a]
                            pick_dac = osm_edge_tt(a, c, ta, D_road, V_path, L_slice)
                            pick_tc = ta + pick_dac + t_serv
                            pick_dcb = osm_edge_tt(c, pick_bb, pick_tc, D_road, V_path, L_slice)
                            break
                wn[pick_ba] = c
                wp[c] = pick_ba
                wn[c] = pick_bb
                wp[pick_bb] = c
                removed[c] = 0
                w_arr[c] = pick_tc
                w_dt[pick_ba] = pick_dac
                w_dt[c] = pick_dcb

        cand_tot = osm_eval_linked(wn, D_road, V_path, L_slice, t_serv, w_arr, w_dt)
        if cand_tot < best_tot - 1e-9:
            best_tot = cand_tot
            s_dest[d_op] += 33.0
            s_rep[r_op] += 33.0
            best_drv = best_tot - (n - 1) * t_serv
            thresh_tot = best_tot + best_drv * dev0 * (1.0 - prog)
            cur_tot = cand_tot
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
                arr[i] = w_arr[i]
                dt_edge[i] = w_dt[i]
        elif cand_tot < cur_tot - 1e-9:
            s_dest[d_op] += 9.0
            s_rep[r_op] += 9.0
            cur_tot = cand_tot
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
                arr[i] = w_arr[i]
                dt_edge[i] = w_dt[i]
        elif cand_tot <= thresh_tot:
            s_dest[d_op] += 3.0
            s_rep[r_op] += 3.0
            cur_tot = cand_tot
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
                arr[i] = w_arr[i]
                dt_edge[i] = w_dt[i]

    return best_tot - (n - 1) * t_serv, iters


@njit(nogil=True, cache=False)
def osm_local_search_fifo(tour, arr, D_road, V_path, L_slice, t_serv, cand_list, t_end_perf):
    """
    Yönlü asimetrik OSM yol ağında FIFO-budanmış Or-opt (L=1,2,3) ve
    asimetrik 2-opt yerel arama (Don't-Look Bits destekli).
    """
    n = tour.shape[0]
    K = min(20, cand_list.shape[1])
    pos = np.empty(n, dtype=np.int32)
    for i in range(n):
        pos[tour[i]] = i

    arr[0] = 0.0
    t_init = 0.0
    for idx in range(n):
        u_i = tour[idx]
        v_i = tour[idx + 1] if idx + 1 < n else tour[0]
        t_init += osm_edge_tt(u_i, v_i, t_init, D_road, V_path, L_slice)
        if idx + 1 < n:
            t_init += t_serv
        arr[idx + 1] = t_init
    dlb = np.zeros(n, dtype=np.uint8)
    improved = True
    checks = 0

    while improved:
        improved = False
        for i in range(1, n):
            checks += 1
            if (checks & 63) == 0 and core.now() >= t_end_perf:
                return arr[n]
            u = tour[i]
            if dlb[u] == 1:
                continue
            found = False
            # 1) Or-opt (L = 1, 2, 3) — yönlü asimetrik graflarda ters çevirme olmadan güçlüdür
            for L in range(1, 4):
                if i + L > n:
                    continue
                for c_idx in range(K):
                    nb = cand_list[u, c_idx]
                    jp = pos[nb]
                    if jp >= i - 1 and jp <= i + L - 1:
                        continue
                    if jp > i + L - 1:
                        t = arr[i - 1]
                        prev_n = tour[i - 1]
                        for k in range(i + L, jp + 1):
                            nxt_n = tour[k]
                            t += osm_edge_tt(prev_n, nxt_n, t, D_road, V_path, L_slice) + t_serv
                            prev_n = nxt_n
                        for k in range(i, i + L):
                            nxt_n = tour[k]
                            t += osm_edge_tt(prev_n, nxt_n, t, D_road, V_path, L_slice) + t_serv
                            prev_n = nxt_n
                        after_n = tour[jp + 1] if jp + 1 < n else tour[0]
                        t += osm_edge_tt(prev_n, after_n, t, D_road, V_path, L_slice)
                        if jp + 1 < n:
                            t += t_serv
                        if t < arr[jp + 1] - 1e-7:
                            buf = np.empty(L, dtype=np.int32)
                            for k in range(L):
                                buf[k] = tour[i + k]
                            for k in range(i, jp - L + 1):
                                tour[k] = tour[k + L]
                            for k in range(L):
                                tour[jp - L + 1 + k] = buf[k]
                            for k in range(i, jp + 1):
                                pos[tour[k]] = k
                                dlb[tour[k]] = 0
                            dlb[tour[i - 1]] = 0
                            tr = arr[i - 1]
                            for idx in range(i - 1, n):
                                u_i = tour[idx]
                                v_i = tour[idx + 1] if idx + 1 < n else tour[0]
                                tr += osm_edge_tt(u_i, v_i, tr, D_road, V_path, L_slice)
                                if idx + 1 < n:
                                    tr += t_serv
                                arr[idx + 1] = tr
                            improved = True
                            found = True
                            break
                    elif jp < i - 1:
                        t = arr[jp]
                        prev_n = tour[jp]
                        for k in range(i, i + L):
                            nxt_n = tour[k]
                            t += osm_edge_tt(prev_n, nxt_n, t, D_road, V_path, L_slice) + t_serv
                            prev_n = nxt_n
                        for k in range(jp + 1, i):
                            nxt_n = tour[k]
                            t += osm_edge_tt(prev_n, nxt_n, t, D_road, V_path, L_slice) + t_serv
                            prev_n = nxt_n
                        after_n = tour[i + L] if i + L < n else tour[0]
                        t += osm_edge_tt(prev_n, after_n, t, D_road, V_path, L_slice)
                        if i + L < n:
                            t += t_serv
                        if t < arr[i + L] - 1e-7:
                            buf = np.empty(L, dtype=np.int32)
                            for k in range(L):
                                buf[k] = tour[i + k]
                            for k in range(i - 1, jp, -1):
                                tour[k + L] = tour[k]
                            for k in range(L):
                                tour[jp + 1 + k] = buf[k]
                            for k in range(jp + 1, i + L):
                                pos[tour[k]] = k
                                dlb[tour[k]] = 0
                            dlb[tour[jp]] = 0
                            tr = arr[jp]
                            for idx in range(jp, n):
                                u_i = tour[idx]
                                v_i = tour[idx + 1] if idx + 1 < n else tour[0]
                                tr += osm_edge_tt(u_i, v_i, tr, D_road, V_path, L_slice)
                                if idx + 1 < n:
                                    tr += t_serv
                                arr[idx + 1] = tr
                            improved = True
                            found = True
                            break
                if found:
                    break
            if found:
                continue

            # 2) Asimetrik 2-opt (segmenti ters çevirip gerçek yönlü kenarlarla doğrular)
            for c_idx in range(K):
                nb = cand_list[u, c_idx]
                j = pos[nb]
                if j <= i + 1 or j >= n:
                    continue
                t = arr[i - 1]
                prev_n = tour[i - 1]
                for k in range(j, i - 1, -1):
                    nxt_n = tour[k]
                    t += osm_edge_tt(prev_n, nxt_n, t, D_road, V_path, L_slice) + t_serv
                    prev_n = nxt_n
                after_n = tour[j + 1] if j + 1 < n else tour[0]
                t += osm_edge_tt(prev_n, after_n, t, D_road, V_path, L_slice)
                if j + 1 < n:
                    t += t_serv
                if t < arr[j + 1] - 1e-7:
                    lo = i
                    hi = j
                    while lo < hi:
                        tmp = tour[lo]
                        tour[lo] = tour[hi]
                        tour[hi] = tmp
                        lo += 1
                        hi -= 1
                    for k in range(i, j + 1):
                        pos[tour[k]] = k
                        dlb[tour[k]] = 0
                    dlb[tour[i - 1]] = 0
                    tr = arr[i - 1]
                    for idx in range(i - 1, n):
                        u_i = tour[idx]
                        v_i = tour[idx + 1] if idx + 1 < n else tour[0]
                        tr += osm_edge_tt(u_i, v_i, tr, D_road, V_path, L_slice)
                        if idx + 1 < n:
                            tr += t_serv
                        arr[idx + 1] = tr
                    improved = True
                    found = True
                    break
            if not found:
                dlb[u] = 1
    return arr[n]


@njit(nogil=True, cache=False)
def osm_run_ils_td_plus(D_road, V_path, L_slice, t_serv, cand_list, seed, t_end_perf):
    np.random.seed(seed)
    n = D_road.shape[0]
    tour = osm_td_nn_tour(D_road, V_path, L_slice, t_serv)
    arr = np.empty(n + 1, dtype=np.float64)
    best_tot = osm_local_search_fifo(tour, arr, D_road, V_path, L_slice, t_serv, cand_list, t_end_perf)
    best_tour = tour.copy()
    kicks = 0
    while core.now() < t_end_perf:
        kicks += 1
        cand = best_tour.copy()
        # Yerel double-bridge kick (n <= 12 küçük örneklerde tüm konumları kapsayan çift takas)
        if n <= 12:
            if n >= 4:
                for _ in range(2):
                    i_sw = np.random.randint(1, n)
                    j_sw = np.random.randint(1, n)
                    if i_sw != j_sw:
                        tmp = cand[i_sw]
                        cand[i_sw] = cand[j_sw]
                        cand[j_sw] = tmp
        elif n > 12:
            span = min(n - 2, 60)
            s0 = np.random.randint(1, n - span + 1)
            q = span // 4
            if q < 1:
                q = 1
            a = s0 + np.random.randint(0, max(1, q))
            b = a + np.random.randint(1, max(2, q))
            c = b + np.random.randint(1, max(2, q))
            d = min(n - 1, c + np.random.randint(1, max(2, q)))
            if a < b < c < d:
                nt = np.empty(n, dtype=np.int32)
                idx = 0
                for k in range(0, a):
                    nt[idx] = cand[k]; idx += 1
                for k in range(c, d):
                    nt[idx] = cand[k]; idx += 1
                for k in range(b, c):
                    nt[idx] = cand[k]; idx += 1
                for k in range(a, b):
                    nt[idx] = cand[k]; idx += 1
                for k in range(d, n):
                    nt[idx] = cand[k]; idx += 1
                cand = nt
        tot = osm_local_search_fifo(cand, arr, D_road, V_path, L_slice, t_serv, cand_list, t_end_perf)
        if tot < best_tot - 1e-7:
            best_tot = tot
            best_tour = cand.copy()
    return best_tot - (n - 1) * t_serv, kicks


@njit(nogil=True, cache=False)
def osm_run_rdp_md(D_road, V_path, L_slice, t_serv, cand_list, seed):
    """Malandraki & Dial (1996) Kısıtlı Dinamik Programlama (Asimetrik OSM)."""
    np.random.seed(seed)
    n = D_road.shape[0]
    H = 128 if n <= 45 else (64 if n <= 140 else 32)
    best_tot = 1e30
    arr = np.empty(n + 1, dtype=np.float64)

    for trial in range(3):
        noise = 0.0 if trial == 0 else 0.05
        # Demet arama: her adımda en düşük t'ye sahip H kısmi turu tut
        cur_tours = np.zeros((1, n), dtype=np.int32)
        cur_vis = np.zeros((1, n), dtype=np.uint8)
        cur_vis[0, 0] = 1
        cur_t = np.zeros(1, dtype=np.float64)
        beam_sz = 1
        kc = min(12, cand_list.shape[1])

        for step in range(1, n):
            max_exp = beam_sz * (kc + 4)
            cand_scores = np.empty(max_exp, dtype=np.float64)
            cand_t = np.empty(max_exp, dtype=np.float64)
            cand_p = np.empty(max_exp, dtype=np.int32)
            cand_v = np.empty(max_exp, dtype=np.int32)
            n_exp = 0

            for b in range(beam_sz):
                u = cur_tours[b, step - 1]
                tb = cur_t[b]
                added = 0
                for j in range(cand_list.shape[1]):
                    v = cand_list[u, j]
                    if cur_vis[b, v] == 0:
                        dt = osm_edge_tt(u, v, tb, D_road, V_path, L_slice)
                        tv = tb + dt + t_serv
                        sc = tv * (1.0 + noise * (np.random.random() - 0.5))
                        cand_scores[n_exp] = sc
                        cand_t[n_exp] = tv
                        cand_p[n_exp] = b
                        cand_v[n_exp] = v
                        n_exp += 1
                        added += 1
                        if added >= kc:
                            break
                if added == 0:
                    for v in range(1, n):
                        if cur_vis[b, v] == 0:
                            dt = osm_edge_tt(u, v, tb, D_road, V_path, L_slice)
                            tv = tb + dt + t_serv
                            cand_scores[n_exp] = tv
                            cand_t[n_exp] = tv
                            cand_p[n_exp] = b
                            cand_v[n_exp] = v
                            n_exp += 1
                            added += 1
                            if added >= 4:
                                break

            ord_c = np.argsort(cand_scores[:n_exp])
            new_sz = min(H, n_exp)
            nxt_tours = np.empty((new_sz, n), dtype=np.int32)
            nxt_vis = np.empty((new_sz, n), dtype=np.uint8)
            nxt_t = np.empty(new_sz, dtype=np.float64)
            for k in range(new_sz):
                idx = ord_c[k]
                b = cand_p[idx]
                v = cand_v[idx]
                for s in range(step):
                    nxt_tours[k, s] = cur_tours[b, s]
                nxt_tours[k, step] = v
                for s in range(n):
                    nxt_vis[k, s] = cur_vis[b, s]
                nxt_vis[k, v] = 1
                nxt_t[k] = cand_t[idx]
            cur_tours = nxt_tours
            cur_vis = nxt_vis
            cur_t = nxt_t
            beam_sz = new_sz

        best_b = 0
        best_b_tot = 1e30
        for b in range(beam_sz):
            u = cur_tours[b, n - 1]
            tot = cur_t[b] + osm_edge_tt(u, 0, cur_t[b], D_road, V_path, L_slice)
            if tot < best_b_tot:
                best_b_tot = tot
                best_b = b
        tour = cur_tours[best_b].copy()
        t_lim = core.now() + 0.15
        tot = osm_local_search_fifo(tour, arr, D_road, V_path, L_slice, t_serv, cand_list, t_lim)
        if tot < best_tot:
            best_tot = tot
    return best_tot - (n - 1) * t_serv


# =====================================================================
# 5. DENEY S11-A: GERÇEK OSM İSTANBUL YOL AĞI ÖLÇEKLEME (n=20..300)
# =====================================================================

def run_osm_scaling_experiment(osm, ibb, mapping, workers=12):
    print("\n" + "=" * 88)
    print("[S11-A] GERÇEK OSM İSTANBUL AVRUPA YAKASI YOL AĞI TD-ATSP (n=20, 60, 120, 200, 300)")
    print("=" * 88)

    L_slice = 3600.0  # 1 gerçek saat = 3600 saniye (06:00–22:00, Z=16)
    V_async_all = ibb["V_weekday_mean"]
    V_sync_all = make_synchronous_speed_table(V_async_all)
    core_mask = (
        (ibb["sensor_lon"] >= 28.65)
        & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96)
        & (ibb["sensor_lat"] <= 41.14)
    )

    configs = [
        # (name, n_nodes, t_serv_s, budget_s, runs, do_hk)
        ("ist_osm20",  20,  900.0, 1.0,  30, True),
        ("ist_osm60",  60,  300.0, 3.0,  30, False),
        ("ist_osm120", 120, 120.0, 5.0,  30, False),
        ("ist_osm200", 200, 60.0,  15.0, 20, False),
        ("ist_osm300", 300, 0.0,   30.0, 15, False),
    ]

    # Numba ısınma
    d_w = np.array([[0.0, 1000.0, 1500.0, 1200.0],
                    [1100.0, 0.0, 900.0, 1400.0],
                    [1600.0, 950.0, 0.0, 1000.0],
                    [1250.0, 1300.0, 1050.0, 0.0]], dtype=np.float64)
    v_w = np.full((4, 4, 16), 12.0, dtype=np.float64)
    ts_w = d_w / 12.0
    cl_w, rl_w = osm_build_cand_lists(ts_w, 3, 3)
    osm_held_karp_exact(d_w, v_w, 3600.0, 60.0)
    t_now = core.now()
    osm_solve_rr(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 1, 0, 2, 0.04, 1, 0.01, t_now + 0.01)
    osm_solve_rr(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 2, 1, 2, 0.04, 1, 0.01, t_now + 0.01)
    osm_solve_alns_td(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 2, 0.08, 1, 0.01, t_now + 0.01)
    osm_run_ils_td_plus(d_w, v_w, 3600.0, 60.0, cl_w, 1, t_now + 0.01)
    osm_run_rdp_md(d_w, v_w, 3600.0, 60.0, cl_w, 1)

    rows = []
    for inst_name, n_nodes, t_serv, budget_s, runs, do_hk in configs:
        sel_sens = select_sensor_subset(ibb, mapping, n_nodes, region_mask=core_mask, min_sep_m=250.0)
        osm_nodes = mapping["sens_osm_node"][sel_sens]
        D_road, p_sids, p_slens = extract_shortest_paths_edge_lists(mapping, osm_nodes)

        # Yol ağı asimetri oranı ve Öklid dolambaçlılık faktörü (detour index)
        xy = mapping["sens_xy"][sel_sens]
        euc = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        mask_off = ~np.eye(n_nodes, dtype=bool)
        detour_ratio = float(np.median(D_road[mask_off] / np.maximum(euc[mask_off], 1.0)))
        asym_pct = float(
            np.mean(np.abs(D_road[mask_off] - D_road.T[mask_off]) / np.maximum(D_road[mask_off], 1.0)) * 100.0
        )

        for regime, V_tbl in [("OSM_Asenkron", V_async_all), ("OSM_Senkron_Kontrol", V_sync_all)]:
            V_path, T_stat = build_path_speed_tensor(D_road, p_sids, p_slens, V_tbl)
            fifo_ok = osm_verify_fifo(D_road, V_path, L_slice, 1000)
            assert fifo_ok, f"FIFO ihlali tespit edildi: {inst_name} {regime}"

            diag = compute_network_phase_diagnostics(V_tbl[sel_sens])
            cl, rl = osm_build_cand_lists(T_stat, 28, 60)
            opt_hk = osm_held_karp_exact(D_road, V_path, L_slice, t_serv) if do_hk else np.nan

            # Statik en yakın komşu + 2-opt referansı yerine 30 paralel koşu
            def worker_fn(task):
                m_name, r_idx = task
                seed = 710000 + n_nodes * 1000 + (0 if regime == "OSM_Asenkron" else 500) + r_idx
                t_e = core.now() + budget_s
                if m_name == "RDP-MD":
                    return m_name, osm_run_rdp_md(D_road, V_path, L_slice, t_serv, cl, seed), 1
                elif m_name == "ILS-TD+":
                    c, it = osm_run_ils_td_plus(D_road, V_path, L_slice, t_serv, cl, seed, t_e)
                    return m_name, c, it
                elif m_name == "ALNS-TD":
                    c, it = osm_solve_alns_td(D_road, V_path, T_stat, L_slice, t_serv, cl, rl, 20, 0.08, seed, budget_s, t_e)
                    return m_name, c, it
                elif m_name == "RR[Rad|Stat]":
                    c, it = osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 0, 20, 0.04, seed, budget_s, t_e)
                    return m_name, c, it
                elif m_name == "RR[Rad|TD]":
                    c, it = osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 1, 20, 0.04, seed, budget_s, t_e)
                    return m_name, c, it
                else:
                    c, it = osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl, rl, 2, 1, 20, 0.04, seed, budget_s, t_e)
                    return m_name, c, it

            methods = ["RDP-MD", "ILS-TD+", "ALNS-TD", "RR[Rad|Stat]", "RR[Rad|TD]", "RR[Ger|TD]"]
            tasks = [(m, r) for r in range(runs) for m in methods]
            res_c = {m: [] for m in methods}
            res_it = {m: [] for m in methods}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for m_name, c_val, it_val in ex.map(worker_fn, tasks):
                    res_c[m_name].append(c_val)
                    res_it[m_name].append(it_val)

            a_stat = np.asarray(res_c["RR[Rad|Stat]"])
            a_td = np.asarray(res_c["RR[Rad|TD]"])
            a_ger = np.asarray(res_c["RR[Ger|TD]"])
            a_alns = np.asarray(res_c["ALNS-TD"])
            a_ils = np.asarray(res_c["ILS-TD+"])
            a_rdp = np.asarray(res_c["RDP-MD"])

            rel_b = (np.mean(a_td) - np.mean(a_stat)) / np.mean(a_stat) * 100.0
            p_b = float(stats.mannwhitneyu(a_td, a_stat, alternative="two-sided").pvalue) if np.std(a_td - a_stat) > 1e-9 else 1.0
            rel_ger = (np.mean(a_ger) - np.mean(a_td)) / np.mean(a_td) * 100.0
            p_ger = float(stats.mannwhitneyu(a_ger, a_td, alternative="two-sided").pvalue) if np.std(a_ger - a_td) > 1e-9 else 1.0
            rel_alns = (np.mean(a_td) - np.mean(a_alns)) / np.mean(a_alns) * 100.0
            p_alns = float(stats.mannwhitneyu(a_td, a_alns, alternative="two-sided").pvalue) if np.std(a_td - a_alns) > 1e-9 else 1.0
            iter_ratio = float(np.mean(res_it["RR[Rad|Stat]"]) / max(1.0, np.mean(res_it["RR[Rad|TD]"])))

            hits = lambda arr: int(np.sum(np.abs(arr - opt_hk) <= 1e-3)) if do_hk else -1

            row = {
                "instance": inst_name,
                "n": n_nodes,
                "regime": regime,
                "t_serv_s": t_serv,
                "budget_s": budget_s,
                "runs": runs,
                "detour_ratio": round(detour_ratio, 3),
                "asymmetry_pct": round(asym_pct, 2),
                "psi_async": diag["psi_async"],
                "phi_peak_hr": diag["phi_peak_hr"],
                "kappa_amp": diag["kappa_amp"],
                "opt_hk_s": round(float(opt_hk), 2) if do_hk else np.nan,
                "rdp_mean_s": round(float(np.mean(a_rdp)), 2),
                "ilstd_plus_mean_s": round(float(np.mean(a_ils)), 2),
                "alns_td_mean_s": round(float(np.mean(a_alns)), 2),
                "rad_stat_mean_s": round(float(np.mean(a_stat)), 2),
                "rad_td_mean_s": round(float(np.mean(a_td)), 2),
                "ger_td_mean_s": round(float(np.mean(a_ger)), 2),
                "rel_b_td_vs_stat_pct": round(rel_b, 3),
                "p_b_td_vs_stat": p_b,
                "rel_ger_vs_radtd_pct": round(rel_ger, 3),
                "p_ger_vs_radtd": p_ger,
                "rel_radtd_vs_alns_pct": round(rel_alns, 3),
                "p_radtd_vs_alns": p_alns,
                "iter_ratio_stat_over_td": round(iter_ratio, 2),
                "hk_hits_stat": hits(a_stat),
                "hk_hits_radtd": hits(a_td),
                "hk_hits_gertd": hits(a_ger),
                "hk_hits_alns": hits(a_alns),
                "hk_hits_ils": hits(a_ils),
            }
            rows.append(row)
            print(
                f"[S11-A] {inst_name:10s} | {regime:19s} | Stat={row['rad_stat_mean_s']:8.1f}s "
                f"RadTD={row['rad_td_mean_s']:8.1f}s (B={rel_b:+.2f}%, p={p_b:.4g}) "
                f"GerTD={row['ger_td_mean_s']:8.1f}s ALNS={row['alns_td_mean_s']:8.1f}s ILS+={row['ilstd_plus_mean_s']:8.1f}s"
            )

    df_out = pd.DataFrame(rows)
    out_csv = BASE_DIR / "results_supp_osm_istanbul.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"[S11-A] Kaydedildi: {out_csv}")
    return df_out


# =====================================================================
# 6. DENEY S11-B: ÇOK GÜNLÜ & ALT-BÖLGELİ ÖNGÖRÜCÜ KARAR KURALI (36 ÖRNEK)
# =====================================================================

def run_predictive_boundary_experiment(osm, ibb, mapping, workers=12):
    """
    36 gerçek OSM İstanbul yol ağı örneği (n=80, 10 koşu, 3.0 sn/koşu):
      - 24 ayrı takvim günü (16 hafta içi + 8 hafta sonu, Ocak & Şubat 2020)
      - 6 mekânsal alt-bölge / koridor (Fatih-Beyoğlu, Şişli-Beşiktaş-Sarıyer,
        Bakırköy-Bağcılar, Başakşehir-Esenyurt, E-5 Güney Koridoru, TEM Kuzey Koridoru)
      - 6 kısmi faz-harmanlamalı kontrollü senkron/yarı-asenkron profil (lambda in {0.0, 0.25, 0.5, 0.75})
        ve 2 tam senkron kontrol (hafta içi + hafta sonu)
    Optimizasyon öncesi ölçülebilir asenkroni (Psi) ve tıkanıklık genliği (kappa)
    ile saat-duyarlı ekleme kazancı (Delta%_TD_vs_Stat) arasında öngörücü regresyon
    ve LOOCV R^2 hesaplar.
    """
    print("\n" + "=" * 88)
    print("[S11-B] ÇOK GÜNLÜ (OCAK-ŞUBAT 2020) & ALT-BÖLGELİ ÖNGÖRÜCÜ SINIR KOŞULU ANALİZİ")
    print("=" * 88)

    L_slice = 3600.0
    n_nodes = 80
    t_serv = 300.0
    budget_s = 3.0
    runs = 10

    # 1) Şehir merkezi (Avrupa Yakası kentsel çekirdek) n=80 yol geometrisi
    core_mask = (
        (ibb["sensor_lon"] >= 28.65)
        & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96)
        & (ibb["sensor_lat"] <= 41.14)
    )
    city_sens = select_sensor_subset(ibb, mapping, n_nodes, region_mask=core_mask, min_sep_m=300.0)
    city_osm = mapping["sens_osm_node"][city_sens]
    D_city, psids_city, pslens_city = extract_shortest_paths_edge_lists(mapping, city_osm)

    V_wd_all = ibb["V_weekday_mean"]
    V_wd_sync = make_synchronous_speed_table(V_wd_all)

    # 2) 6 farklı kentsel alt-bölge (farklı mekânsal faz heterojenliği sunar)
    slat = ibb["sensor_lat"]
    slon = ibb["sensor_lon"]
    subregions = [
        ("sub_cbd_east", (slon >= 28.88) & (slat <= 41.12)),
        ("sub_west_outer", (slon <= 28.78)),
        ("sub_mid_ring", (slon >= 28.76) & (slon <= 28.91)),
        ("sub_south_e5", (slat <= 41.035)),
        ("sub_north_tem", (slat >= 41.045)),
        ("sub_bosphorus_corridor", (slon >= 28.91)),
    ]

    instances = []
    # A) 24 gerçek takvim günü (Ocak + Şubat 2020)
    daily_V = ibb["daily_V"]
    daily_dates = ibb["daily_dates"]
    daily_dows = ibb["daily_dows"]
    for d_i in range(len(daily_dates)):
        day_type = "weekday" if int(daily_dows[d_i]) < 5 else "weekend"
        instances.append((
            f"day_{daily_dates[d_i]}",
            day_type,
            city_sens,
            D_city,
            psids_city,
            pslens_city,
            daily_V[d_i],
        ))

    # B) 6 gerçek alt-bölge (2 aylık hafta içi ortalaması)
    for r_name, r_mask in subregions:
        if int(np.sum(r_mask)) < 45:
            continue
        rn = min(n_nodes, int(np.sum(r_mask)) - 2)
        rsens = select_sensor_subset(ibb, mapping, rn, region_mask=r_mask, min_sep_m=150.0)
        rosm = mapping["sens_osm_node"][rsens]
        Dr, psr, plr = extract_shortest_paths_edge_lists(mapping, rosm)
        instances.append((r_name, "subregion_weekday", rsens, Dr, psr, plr, V_wd_all))

    # C) 6 kontrollü faz-karışım derecesi (lambda = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    #    V(lambda) = (1-lambda)*V_sync + lambda*V_async  -> saf faz şiddeti süpürmesi!
    for lam in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        V_mix = (1.0 - lam) * V_wd_sync + lam * V_wd_all
        instances.append((
            f"phase_mix_{int(round(lam * 100)):03d}",
            "phase_sweep",
            city_sens,
            D_city,
            psids_city,
            pslens_city,
            V_mix,
        ))

    rows = []
    for inst_id, category, s_idx, D_r, p_sids, p_slens, V_tbl in instances:
        V_path, T_stat = build_path_speed_tensor(D_r, p_sids, p_slens, V_tbl)
        diag = compute_network_phase_diagnostics(V_tbl[s_idx])
        cl, rl = osm_build_cand_lists(T_stat, 28, 60)

        def w_fn(task):
            m_name, r_i = task
            seed = 820000 + abs(hash(inst_id)) % 100000 + r_i
            t_e = core.now() + budget_s
            if m_name == "Stat":
                c, _ = osm_solve_rr(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 0, 20, 0.04, seed, budget_s, t_e)
            elif m_name == "TD":
                c, _ = osm_solve_rr(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 1, 20, 0.04, seed, budget_s, t_e)
            else:
                c, _ = osm_solve_alns_td(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 20, 0.08, seed, budget_s, t_e)
            return m_name, c

        tasks = [(m, r) for r in range(runs) for m in ["Stat", "TD", "ALNS"]]
        out_m = {"Stat": [], "TD": [], "ALNS": []}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val in ex.map(w_fn, tasks):
                out_m[m_name].append(c_val)

        a_st = np.asarray(out_m["Stat"])
        a_td = np.asarray(out_m["TD"])
        a_al = np.asarray(out_m["ALNS"])
        delta_pct = float((np.mean(a_td) - np.mean(a_st)) / np.mean(a_st) * 100.0)
        p_val = float(stats.mannwhitneyu(a_td, a_st, alternative="two-sided").pvalue) if np.std(a_td - a_st) > 1e-9 else 1.0
        delta_alns = float((np.mean(a_al) - np.mean(a_st)) / np.mean(a_st) * 100.0)

        rows.append({
            "instance_id": inst_id,
            "category": category,
            "n": len(s_idx),
            "psi_async": diag["psi_async"],
            "phi_peak_hr": diag["phi_peak_hr"],
            "kappa_amp": diag["kappa_amp"],
            "psi_x_kappa": diag["psi_x_kappa"],
            "cv_speed": diag["cv_speed"],
            "stat_mean_s": round(float(np.mean(a_st)), 2),
            "td_mean_s": round(float(np.mean(a_td)), 2),
            "alns_mean_s": round(float(np.mean(a_al)), 2),
            "delta_td_vs_stat_pct": round(delta_pct, 3),
            "p_td_vs_stat": p_val,
            "delta_alns_vs_stat_pct": round(delta_alns, 3),
        })
        print(
            f"[S11-B] {inst_id:22s} ({category:17s}) | Psi={diag['psi_async']:.3f} "
            f"Kappa={diag['kappa_amp']:.3f} Psi*K={diag['psi_x_kappa']:.3f} -> "
            f"Delta_TD={delta_pct:+.2f}% (p={p_val:.3g})"
        )

    df_b = pd.DataFrame(rows)
    out_csv = BASE_DIR / "results_supp_osm_multiday_boundary.csv"
    df_b.to_csv(out_csv, index=False)

    # Öngörücü regresyon & LOOCV R^2 analizi (tüm 36 örnek VE yalnızca 30 doğal gün/bölge)
    reg_summary = []
    for subset_name, sub_df in [
        ("all_36_instances", df_b),
        ("natural_30_days_subregions", df_b[df_b["category"] != "phase_sweep"]),
        ("calendar_24_days_only", df_b[df_b["category"].isin(["weekday", "weekend"])]),
    ]:
        y = sub_df["delta_td_vs_stat_pct"].values
        x_int = sub_df["psi_x_kappa"].values
        x_psi = sub_df["psi_async"].values
        x_kap = sub_df["kappa_amp"].values
        r_pear, p_pear = stats.pearsonr(x_int, y)
        r_spear, p_spear = stats.spearmanr(x_int, y)

        # Basit doğrusal model: y = b0 + b1 * (Psi * Kappa)
        X1 = np.column_stack([np.ones(len(y)), x_int])
        beta1, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
        yhat1 = X1 @ beta1
        r2_in = float(1.0 - np.sum((y - yhat1) ** 2) / np.sum((y - np.mean(y)) ** 2))

        # Leave-One-Out Cross-Validation (LOOCV) R^2
        preds_loo = np.empty_like(y)
        for i in range(len(y)):
            m_tr = np.arange(len(y)) != i
            b_i, _, _, _ = np.linalg.lstsq(X1[m_tr], y[m_tr], rcond=None)
            preds_loo[i] = float(X1[i] @ b_i)
        r2_loocv = float(1.0 - np.sum((y - preds_loo) ** 2) / np.sum((y - np.mean(y)) ** 2))
        rmse_loocv = float(np.sqrt(np.mean((y - preds_loo) ** 2)))

        # Çoklu doğrusal model: y = b0 + b1*Psi + b2*Kappa + b3*(Psi*Kappa)
        X3 = np.column_stack([np.ones(len(y)), x_psi, x_kap, x_int])
        preds_loo3 = np.empty_like(y)
        for i in range(len(y)):
            m_tr = np.arange(len(y)) != i
            b_i, _, _, _ = np.linalg.lstsq(X3[m_tr], y[m_tr], rcond=None)
            preds_loo3[i] = float(X3[i] @ b_i)
        r2_loocv3 = float(1.0 - np.sum((y - preds_loo3) ** 2) / np.sum((y - np.mean(y)) ** 2))

        # Sıfır geçiş eşiği: b0 + b1 * theta* = 0  => theta* = -b0 / b1
        theta_star = float(-beta1[0] / beta1[1]) if abs(beta1[1]) > 1e-9 else np.nan
        reg_summary.append({
            "subset": subset_name,
            "n_instances": len(y),
            "pearson_r_psi_kappa": round(float(r_pear), 4),
            "pearson_p": float(p_pear),
            "spearman_r_psi_kappa": round(float(r_spear), 4),
            "spearman_p": float(p_spear),
            "ols_intercept_b0": round(float(beta1[0]), 4),
            "ols_slope_b1": round(float(beta1[1]), 4),
            "r2_in_sample": round(r2_in, 4),
            "r2_loocv_1var": round(r2_loocv, 4),
            "rmse_loocv_pct": round(rmse_loocv, 4),
            "r2_loocv_3var": round(r2_loocv3, 4),
            "breakeven_theta_psi_kappa": round(theta_star, 4),
        })

    df_reg = pd.DataFrame(reg_summary)
    reg_csv = BASE_DIR / "results_supp_boundary_regression.csv"
    df_reg.to_csv(reg_csv, index=False)
    print("\n[S11-B] Öngörücü Sınır Koşulu Regresyon Özeti:")
    print(df_reg.to_string(index=False))
    return df_b, df_reg


# =====================================================================
# 7. DENEY S11-C: 60 SANİYELİK YAKINSAMA (GERÇEK OSM n=200 & BÜYÜK TSPLIB)
# =====================================================================

def run_long_budget_60s_experiment(osm, ibb, mapping, workers=10):
    """
    60 saniyelik eşit uzun süre bütçesi altında tüm ana yöntemlerin
    (RR[Rad|Stat], RR[Rad|TD], RR[Ger|TD], ILS-TD+, ALNS-TD(20, 0.08))
    hem gerçek OSM İstanbul yol ağında (ist_osm200, n=200) hem de en büyük
    TSPLIB haritalarında (pr1002, d1291, rl1323) 10'ar koşuluk yakınsama kıyaslaması.
    """
    print("\n" + "=" * 88)
    print("[S11-C] 60 SANİYELİK UZUN BÜTÇE YAKINSAMA ANALİZİ (OSM n=200 + 3 BÜYÜK TSPLIB)")
    print("=" * 88)

    rows = []
    # 1) Gerçek OSM İstanbul n=200 (15s ve 60s)
    L_slice = 3600.0
    core_mask = (
        (ibb["sensor_lon"] >= 28.65)
        & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96)
        & (ibb["sensor_lat"] <= 41.14)
    )
    sel_sens = select_sensor_subset(ibb, mapping, 200, region_mask=core_mask, min_sep_m=250.0)
    D_r, p_sids, p_slens = extract_shortest_paths_edge_lists(mapping, mapping["sens_osm_node"][sel_sens])
    V_path, T_stat = build_path_speed_tensor(D_r, p_sids, p_slens, ibb["V_weekday_mean"])
    cl, rl = osm_build_cand_lists(T_stat, 28, 60)

    for bud in [15.0, 60.0]:
        methods = ["RR[Rad|Stat]", "RR[Rad|TD]", "RR[Ger|TD]", "ILS-TD+", "ALNS-TD"]
        runs = 10

        def w_osm(task):
            m_name, r_i = task
            seed = 930000 + int(bud) * 100 + r_i
            t_e = core.now() + bud
            if m_name == "RR[Rad|Stat]":
                c, it = osm_solve_rr(D_r, V_path, T_stat, L_slice, 60.0, cl, rl, 1, 0, 20, 0.04, seed, bud, t_e)
            elif m_name == "RR[Rad|TD]":
                c, it = osm_solve_rr(D_r, V_path, T_stat, L_slice, 60.0, cl, rl, 1, 1, 20, 0.04, seed, bud, t_e)
            elif m_name == "RR[Ger|TD]":
                c, it = osm_solve_rr(D_r, V_path, T_stat, L_slice, 60.0, cl, rl, 2, 1, 20, 0.04, seed, bud, t_e)
            elif m_name == "ILS-TD+":
                c, it = osm_run_ils_td_plus(D_r, V_path, L_slice, 60.0, cl, seed, t_e)
            else:
                c, it = osm_solve_alns_td(D_r, V_path, T_stat, L_slice, 60.0, cl, rl, 20, 0.08, seed, bud, t_e)
            return m_name, c, it

        tasks = [(m, r) for r in range(runs) for m in methods]
        res = {m: [] for m in methods}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val, _ in ex.map(w_osm, tasks):
                res[m_name].append(c_val)

        a_st = np.asarray(res["RR[Rad|Stat]"])
        a_td = np.asarray(res["RR[Rad|TD]"])
        a_ger = np.asarray(res["RR[Ger|TD]"])
        a_ils = np.asarray(res["ILS-TD+"])
        a_al = np.asarray(res["ALNS-TD"])
        rel_b = (np.mean(a_td) - np.mean(a_st)) / np.mean(a_st) * 100.0
        p_b = float(stats.mannwhitneyu(a_td, a_st, alternative="two-sided").pvalue)
        rel_ga = (np.mean(a_ger) - np.mean(a_al)) / np.mean(a_al) * 100.0
        p_ga = float(stats.mannwhitneyu(a_ger, a_al, alternative="two-sided").pvalue)

        rows.append({
            "domain": "OSM_Istanbul",
            "instance": "ist_osm200",
            "n": 200,
            "budget_s": bud,
            "runs": runs,
            "metric": "drive_seconds",
            "rad_stat_mean": round(float(np.mean(a_st)), 2),
            "rad_td_mean": round(float(np.mean(a_td)), 2),
            "ger_td_mean": round(float(np.mean(a_ger)), 2),
            "ilstd_plus_mean": round(float(np.mean(a_ils)), 2),
            "alns_td_mean": round(float(np.mean(a_al)), 2),
            "delta_td_vs_stat_pct": round(rel_b, 3),
            "p_td_vs_stat": p_b,
            "delta_ger_vs_alns_pct": round(rel_ga, 3),
            "p_ger_vs_alns": p_ga,
        })
        print(
            f"[S11-C] ist_osm200 (bud={bud:4.0f}s) | Stat={np.mean(a_st):.1f}s "
            f"RadTD={np.mean(a_td):.1f}s ({rel_b:+.2f}%, p={p_b:.4g}) "
            f"GerTD={np.mean(a_ger):.1f}s ALNS={np.mean(a_al):.1f}s (Ger-ALNS={rel_ga:+.2f}%, p={p_ga:.3g}) "
            f"ILS+={np.mean(a_ils):.1f}s"
        )

    # 2) 3 Büyük TSPLIB haritası (pr1002, d1291, rl1323) — 60 sn eşit bütçe (10 koşu)
    lb_map = {"pr1002": 259045.0, "d1291": 50801.0, "rl1323": 270199.0}
    for m_id in ["pr1002", "d1291", "rl1323"]:
        D, P = core.load_coords_and_dist(m_id)
        shift, amp, T_per = core.build_td_params(D, P, 1.0)
        cand_l = core.build_cand_list(D, 28)
        rad_l = core.build_cand_list(D, 60)
        lb = lb_map[m_id] * (1.0 + float(np.min(amp)) * (math.sin(math.pi / 16.0) ** 2))
        bud = 60.0
        runs = 10
        methods = ["RR[Rad|Stat]", "RR[Rad|TD]", "RR[Ger|TD]", "ALNS-TD"]

        def w_tsp(task):
            m_name, r_i = task
            seed = 940000 + len(m_id) * 1000 + r_i
            if m_name == "RR[Rad|Stat]":
                c, _, _ = core.solve_rr(D, shift, amp, T_per, cand_l, rad_l, bud, seed, 20, 0.04, 1, False)
            elif m_name == "RR[Rad|TD]":
                c, _, _ = core.solve_rr(D, shift, amp, T_per, cand_l, rad_l, bud, seed, 20, 0.04, 1, True)
            elif m_name == "RR[Ger|TD]":
                c, _, _ = core.solve_rr(D, shift, amp, T_per, cand_l, rad_l, bud, seed, 20, 0.04, 2, True)
            else:
                c, _, _ = alns_mod.solve_alns_td_tsplib(D, shift, amp, T_per, cand_l, rad_l, bud, seed, 20, 0.08)
            return m_name, (c / lb - 1.0) * 100.0

        tasks = [(m, r) for r in range(runs) for m in methods]
        res = {m: [] for m in methods}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, g_val in ex.map(w_tsp, tasks):
                res[m_name].append(g_val)

        a_st = np.asarray(res["RR[Rad|Stat]"])
        a_td = np.asarray(res["RR[Rad|TD]"])
        a_ger = np.asarray(res["RR[Ger|TD]"])
        a_al = np.asarray(res["ALNS-TD"])
        rel_b = ((100.0 + np.mean(a_td)) - (100.0 + np.mean(a_st))) / (100.0 + np.mean(a_st)) * 100.0
        p_b = float(stats.mannwhitneyu(a_td, a_st, alternative="two-sided").pvalue)
        rel_ga = ((100.0 + np.mean(a_ger)) - (100.0 + np.mean(a_al))) / (100.0 + np.mean(a_al)) * 100.0
        p_ga = float(stats.mannwhitneyu(a_ger, a_al, alternative="two-sided").pvalue)

        rows.append({
            "domain": "TSPLIB_PhaseShifted",
            "instance": m_id,
            "n": P.shape[0],
            "budget_s": bud,
            "runs": runs,
            "metric": "pct_above_LB",
            "rad_stat_mean": round(float(np.mean(a_st)), 2),
            "rad_td_mean": round(float(np.mean(a_td)), 2),
            "ger_td_mean": round(float(np.mean(a_ger)), 2),
            "ilstd_plus_mean": np.nan,
            "alns_td_mean": round(float(np.mean(a_al)), 2),
            "delta_td_vs_stat_pct": round(rel_b, 3),
            "p_td_vs_stat": p_b,
            "delta_ger_vs_alns_pct": round(rel_ga, 3),
            "p_ger_vs_alns": p_ga,
        })
        print(
            f"[S11-C] {m_id:10s} (bud=  60s) | Stat={np.mean(a_st):.2f}% "
            f"RadTD={np.mean(a_td):.2f}% ({rel_b:+.2f}%, p={p_b:.4g}) "
            f"GerTD={np.mean(a_ger):.2f}% ALNS={np.mean(a_al):.2f}% (Ger-ALNS={rel_ga:+.2f}%, p={p_ga:.3g})"
        )

    df_c = pd.DataFrame(rows)
    out_csv = BASE_DIR / "results_supp_long_budget_60s.csv"
    df_c.to_csv(out_csv, index=False)
    print(f"[S11-C] Kaydedildi: {out_csv}")
    return df_c


if __name__ == "__main__":
    t_all = time.time()
    osm = load_istanbul_osm_roadnet()
    ibb = load_ibb_two_months()
    mapping = precompute_osm_road_mapping(osm, ibb)
    print(
        f"[OSM-MAP] Sensör-yol eşleme medyan mesafesi: {np.median(mapping['sens_snap_dist_m']):.1f} m; "
        f"Yol kenarı-sensör medyan mesafesi: {np.median(mapping['edge_sens_dist_m']):.1f} m "
        f"(P90: {np.percentile(mapping['edge_sens_dist_m'], 90):.1f} m)"
    )

    run_osm_scaling_experiment(osm, ibb, mapping, workers=12)
    run_predictive_boundary_experiment(osm, ibb, mapping, workers=12)
    run_long_budget_60s_experiment(osm, ibb, mapping, workers=10)
    print(f"\n[AŞAMA 2 TAMAMLANDI] Toplam süre: {(time.time() - t_all) / 60.0:.2f} dk")
