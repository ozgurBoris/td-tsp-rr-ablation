#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD-TSP v2 — Aşama 2 (Q1) Deney Yürütücüsü (`S11-D`, `S11-A`, `S11-B1`, `S11-B2`, `S11-C`):
  - S11-D: 9 TSPLIB haritasında 3-kademeli yeniden ekleme ayrıştırması:
           Dist (Öklid O(1)) vs MeanTime (Statik Ortalama Süre O(1)) vs Clock-TD (Saat-Duyarlı B+).
  - S11-A: Gerçek yönlü OpenStreetMap İstanbul Avrupa Yakası yol ağı (|V|=259.521, |A|=456.884)
           ve 2 aylık (Ocak–Şubat 2020) ölçeklenmemiş ham İBB saatlik hızları (N=1.077 sensör)
           üzerinde n in {20, 60, 120, 200, 300} Asenkron vs. Saf Nedensel Senkron Kontrol.
  - S11-B1: Ocak–Şubat 2020 döneminden 24 ayrı gerçek takvim gününde (16 hafta içi + 8 hafta sonu)
            günlük değişkenlik analizi (OSM İstanbul n=200).
  - S11-B2: İki boyutlu (Yerel Faz Ayrışması Psi_local × Kenar Tıkanıklık Genliği kappa_edge)
            öngörücü sınır yüzeyi ve LOOCV R^2 karar kuralı (TSPLIB + OSM İstanbul).
  - S11-C: 60 saniyelik eşit uzun bütçe yakınsama kıyaslaması (ist_osm200, ist_osm300,
           pr1002, d1291, rl1323).
"""

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats

import td_rr_v2 as core
import td_rr_v2_real_and_alns as alns_mod
import td_rr_v2_q1_roadnet as road

BASE_DIR = Path(__file__).resolve().parent


# =====================================================================
# 1. YARDIMCI NUMBA ÇÖZÜCÜLER (MeanTime O(1) ve Saf Statik R&R)
# =====================================================================

@njit(nogil=True, cache=False)
def solve_rr_meantime_tsplib(D, T_mean, shift, amp, T_period, cand_list, rad_list, time_limit, seed, mmax, dev0):
    """
    TSPLIB 8-dilimli modelde B- (MeanTime): Yeniden eklemede O(1) statik ortalama
    kenar süresi T_mean = D * (1 + 0.5*A_uv) kullanır (radyal hız farkını bilir,
    saati/fazı yoksayar), kabul aşamasında tam TD süresini değerlendirir.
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
    removed = np.zeros(n, dtype=np.uint8)
    edge_seen = np.zeros(n, dtype=np.int64)
    rem = np.empty(mmax + 1, dtype=np.int64)
    for i in range(n):
        u = cur[i]
        cn[u] = cur[(i + 1) % n]
        cp[u] = cur[(i - 1) % n]
    best_len, _, _, _ = core.compute_node_tension_and_arr(cn, cp, D, shift, amp, T_period, cand_list)
    dev = dev0
    it = 0
    stamp = 0
    while True:
        it += 1
        if (it & 63) == 0:
            t_now = core.now()
            if t_now >= deadline:
                break
            dev = dev0 * (1.0 - min(1.0, (t_now - t_start) / time_limit))
        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
        m = np.random.randint(2, mmax + 1)
        c0 = np.random.randint(0, n)
        rem[0] = c0
        removed[c0] = 1
        cnt = 1
        for j in range(KR):
            if cnt >= m:
                break
            v = rad_list[c0, j]
            if removed[v] == 0:
                removed[v] = 1
                rem[cnt] = v
                cnt += 1
        for r in range(cnt):
            u = rem[r]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
        forbid_c0_old = np.random.rand() < 0.50
        old_p0 = cp[c0]
        old_s0 = cn[c0]
        for r in range(cnt - 1, 0, -1):
            q = np.random.randint(0, r + 1)
            rem[r], rem[q] = rem[q], rem[r]
        for r in range(cnt):
            c = rem[r]
            best_d = 1e30
            ba = -1
            bb = -1
            stamp += 1
            for j in range(K):
                v = cand_list[c, j]
                if removed[v] == 1:
                    continue
                p = wp[v]
                if edge_seen[p] != stamp:
                    edge_seen[p] = stamp
                    if not (forbid_c0_old and c == c0 and p == old_p0 and v == old_s0):
                        dl = T_mean[p, c] + T_mean[c, v] - T_mean[p, v]
                        if dl < best_d:
                            best_d = dl
                            ba = p
                            bb = v
                s = wn[v]
                if edge_seen[v] != stamp:
                    edge_seen[v] = stamp
                    if not (forbid_c0_old and c == c0 and v == old_p0 and s == old_s0):
                        dl = T_mean[v, c] + T_mean[c, s] - T_mean[v, s]
                        if dl < best_d:
                            best_d = dl
                            ba = v
                            bb = s
            if ba == -1:
                for a in range(n):
                    if removed[a] == 0:
                        ba = a
                        bb = wn[a]
                        break
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            removed[c] = 0
        t = 0.0
        u = 0
        for _ in range(n):
            v = wn[u]
            t += core.edge_travel_time(u, v, t, D, shift, amp, T_period)
            u = v
        if t < best_len * (1.0 + dev):
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            if t < best_len:
                best_len = t
    return best_len, it


@njit(nogil=True, cache=False)
def osm_solve_pure_static_rr(D_road, V_path, T_stat, L_slice, t_serv, cand_list, rad_list, mmax, dev0, seed, time_budget, t_end_perf):
    """
    Saf Statik Yol Ağı R&R: Hem yeniden eklemede hem kabulde yalnızca statik
    ortalama yol süresini T_stat(u, v) minimize eder; en iyi statik turun
    gerçek TD seyahat süresini (sürüş saniyesi) döndürür.
    """
    np.random.seed(seed)
    n = D_road.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]
    # Statik NN başlangıç
    vis = np.zeros(n, dtype=np.uint8)
    tour = np.empty(n, dtype=np.int32)
    tour[0] = 0
    vis[0] = 1
    for step in range(1, n):
        u = tour[step - 1]
        bv = -1
        bd = 1e30
        for v in range(1, n):
            if vis[v] == 0 and T_stat[u, v] < bd:
                bd = T_stat[u, v]
                bv = v
        tour[step] = bv
        vis[bv] = 1

    cn = np.empty(n, dtype=np.int32)
    cp = np.empty(n, dtype=np.int32)
    cur_stat = 0.0
    for i in range(n):
        u = tour[i]
        v = tour[i + 1] if i + 1 < n else tour[0]
        cn[u] = v
        cp[v] = u
        cur_stat += T_stat[u, v]
    best_stat = cur_stat
    best_cn = cn.copy()

    wn = np.empty(n, dtype=np.int32)
    wp = np.empty(n, dtype=np.int32)
    removed = np.zeros(n, dtype=np.uint8)
    rem = np.empty(n, dtype=np.int32)
    edge_seen = np.zeros(n, dtype=np.int32)
    stamp = 0
    m_cap = min(mmax, n - 3)
    if m_cap < 2:
        m_cap = 2
    iters = 0
    t_start = t_end_perf - time_budget
    thresh = best_stat * (1.0 + dev0)

    while True:
        if (iters & 63) == 0:
            now = core.now()
            if now >= t_end_perf:
                break
            prog = min(1.0, max(0.0, (now - t_start) / time_budget))
            thresh = best_stat * (1.0 + dev0 * (1.0 - prog))
        iters += 1
        m = np.random.randint(2, m_cap + 1)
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
        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
        for idx in range(count):
            u = rem[idx]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
        for i in range(count - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            rem[i], rem[j] = rem[j], rem[i]
        old_p0 = cp[c0]
        old_s0 = cn[c0]
        forbid = np.random.random() < 0.50
        for idx in range(count):
            c = rem[idx]
            stamp += 1
            if stamp > 2000000000:
                edge_seen[:] = 0
                stamp = 1
            best_d = 1e30
            ba = -1
            bb = -1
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
                    if forbid and c == c0 and a == old_p0 and b == old_s0:
                        continue
                    d_val = T_stat[a, c] + T_stat[c, b] - T_stat[a, b]
                    if d_val < best_d:
                        best_d = d_val
                        ba = a
                        bb = b
            if ba == -1:
                for a in range(n):
                    if removed[a] == 0:
                        ba = a
                        bb = wn[a]
                        break
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            removed[c] = 0
        # Statik maliyet hesapla
        cand_s = 0.0
        u = 0
        for _ in range(n):
            v = wn[u]
            cand_s += T_stat[u, v]
            u = v
        if cand_s < best_stat - 1e-9:
            best_stat = cand_s
            for i in range(n):
                best_cn[i] = wn[i]
        if cand_s <= thresh:
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]

    # En iyi statik turun gerçek TD sürüş süresini ölç (ileri ve ters yönde en iyisi değil, yönlü asimetrik tur!)
    arr = np.empty(n, dtype=np.float64)
    dt_e = np.empty(n, dtype=np.float64)
    td_tot = road.osm_eval_linked(best_cn, D_road, V_path, L_slice, t_serv, arr, dt_e)
    return td_tot - (n - 1) * t_serv, iters


def compute_local_edge_diagnostics_from_speed_tensor(V_path, cand_list, k_nn=10):
    """
    Optimizasyon öncesi tamamen gözlemlenebilir iki yerel kenar metriği:
      1) psi_local: Her düğüm u'nun K en yakın komşusuna giden kenarların saatlik
         hız profilleri arasındaki ortalama Pearson korelasyon uzaklığı (1 - r).
         B+ yalnızca yerel aday penceresindeki (cand_list) kenarları kıyasladığı
         için, B+'nın kazanması için yerel komşuluk içinde faz ayrışması gerekir!
      2) kappa_edge: Yerel komşuluk kenarlarının ortalama (v_max / v_min - 1)
         yavaşlama genliği.
    """
    n = V_path.shape[0]
    k_use = min(k_nn, cand_list.shape[1])
    psi_vals = []
    kap_vals = []
    for u in range(n):
        nbs = cand_list[u, :k_use]
        M = V_path[u, nbs, :]  # (k_use, Z)
        vmax = np.max(M, axis=1)
        vmin = np.min(M, axis=1)
        kap_vals.append(float(np.mean(vmax / np.maximum(vmin, 1e-6) - 1.0)))
        Mc = M - np.mean(M, axis=1, keepdims=True)
        norms = np.linalg.norm(Mc, axis=1, keepdims=True)
        if np.all(norms < 1e-8):
            psi_vals.append(0.0)
        else:
            Mn = Mc / np.maximum(norms, 1e-9)
            C = np.clip(Mn @ Mn.T, -1.0, 1.0)
            iu = np.triu_indices(k_use, k=1)
            psi_vals.append(float(1.0 - np.mean(C[iu])))
    psi_loc = float(np.mean(psi_vals))
    kap_edg = float(np.mean(kap_vals))
    return psi_loc, kap_edg, psi_loc * kap_edg


def compute_tsplib_local_edge_diagnostics(D, shift, amp, cand_list, k_nn=10):
    """8-dilimli TSPLIB modeli için aynı (psi_local, kappa_edge) metriklerini hesaplar."""
    n = D.shape[0]
    Z = 8
    g = np.array([0.5 + 0.5 * math.sin(2.0 * math.pi * (k + 0.5) / Z) for k in range(Z)], dtype=np.float64)
    k_use = min(k_nn, cand_list.shape[1])
    # 16 noktalı ızgara üzerinde her yerel kenarın saatlik anlık hızı
    t_grid = np.linspace(0.0, 1.0, 16, endpoint=False)
    psi_vals = []
    kap_vals = []
    for u in range(n):
        nbs = cand_list[u, :k_use]
        M = np.empty((k_use, 16), dtype=np.float64)
        for j in range(k_use):
            v = int(nbs[j])
            A_uv = 0.5 * (amp[u] + amp[v])
            s_uv = 0.5 * (shift[u] + shift[v])
            idx = np.floor((t_grid + s_uv) * Z).astype(int) % Z
            M[j, :] = 1.0 / (1.0 + A_uv * g[idx])
        vmax = np.max(M, axis=1)
        vmin = np.min(M, axis=1)
        kap_vals.append(float(np.mean(vmax / np.maximum(vmin, 1e-6) - 1.0)))
        Mc = M - np.mean(M, axis=1, keepdims=True)
        norms = np.linalg.norm(Mc, axis=1, keepdims=True)
        if np.all(norms < 1e-8):
            psi_vals.append(0.0)
        else:
            Mn = Mc / np.maximum(norms, 1e-9)
            C = np.clip(Mn @ Mn.T, -1.0, 1.0)
            iu = np.triu_indices(k_use, k=1)
            psi_vals.append(float(1.0 - np.mean(C[iu])))
    psi_loc = float(np.mean(psi_vals))
    kap_edg = float(np.mean(kap_vals))
    return psi_loc, kap_edg, psi_loc * kap_edg


def warmup_all_numba():
    d_w = np.array([[0.0, 1000.0, 1500.0, 1200.0],
                    [1100.0, 0.0, 900.0, 1400.0],
                    [1600.0, 950.0, 0.0, 1000.0],
                    [1250.0, 1300.0, 1050.0, 0.0]], dtype=np.float64)
    v_w = np.full((4, 4, 16), 12.0, dtype=np.float64)
    ts_w = d_w / 12.0
    cl_w, rl_w = road.osm_build_cand_lists(ts_w, 3, 3)
    road.osm_held_karp_exact(d_w, v_w, 3600.0, 60.0)
    t_now = core.now()
    road.osm_solve_rr(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 1, 0, 2, 0.04, 1, 0.01, t_now + 0.01)
    road.osm_solve_rr(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 2, 1, 2, 0.04, 1, 0.01, t_now + 0.01)
    road.osm_solve_alns_td(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 2, 0.08, 1, 0.01, t_now + 0.01)
    road.osm_run_ils_td_plus(d_w, v_w, 3600.0, 60.0, cl_w, 1, t_now + 0.01)
    road.osm_run_rdp_md(d_w, v_w, 3600.0, 60.0, cl_w, 1)
    osm_solve_pure_static_rr(d_w, v_w, ts_w, 3600.0, 60.0, cl_w, rl_w, 2, 0.04, 1, 0.01, t_now + 0.01)

    D_t, P_t = core.load_coords_and_dist("eil51")
    sh_t, am_t, Tp_t = core.build_td_params(D_t, P_t, 1.0)
    Tm_t = np.ascontiguousarray(D_t * (1.0 + 0.25 * (am_t[:, None] + am_t[None, :])))
    cl_t = core.build_cand_list(D_t, 28)
    rl_t = core.build_cand_list(D_t, 60)
    core.solve_rr(D_t, sh_t, am_t, Tp_t, cl_t, rl_t, 0.02, 1, 10, 0.04, 1, False)
    core.solve_rr(D_t, sh_t, am_t, Tp_t, cl_t, rl_t, 0.02, 1, 10, 0.04, 1, True)
    core.solve_rr(D_t, sh_t, am_t, Tp_t, cl_t, rl_t, 0.02, 1, 10, 0.04, 2, True)
    solve_rr_meantime_tsplib(D_t, Tm_t, sh_t, am_t, Tp_t, cl_t, rl_t, 0.02, 1, 10, 0.04)
    alns_mod.solve_alns_td_tsplib(D_t, sh_t, am_t, Tp_t, cl_t, rl_t, 0.02, 1, 10, 0.08)


# =====================================================================
# 2. S11-D: 9 TSPLIB HARİTASINDA Dist vs O(1) MeanTime vs Clock-TD
# =====================================================================

def run_s11d_meantime_ablation(workers=14):
    print("\n" + "=" * 88)
    print("[S11-D] 9 TSPLIB HARİTASINDA 3-KADEMELİ AYRIŞTIRMA: Dist vs MeanTime O(1) vs Clock-TD")
    print("=" * 88)
    maps = [
        ("eil51", 1.0), ("berlin52", 1.0), ("kroA100", 2.0),
        ("ch150", 2.0), ("a280", 4.0), ("lin318", 4.0),
        ("pcb442", 6.0), ("rat575", 6.0), ("pr1002", 10.0),
    ]
    runs = 20
    rows = []
    for inst, bud in maps:
        D, P = core.load_coords_and_dist(inst)
        sh, am, Tp = core.build_td_params(D, P, 1.0)
        A_uv = 0.5 * (am[:, None] + am[None, :])
        T_mean = np.ascontiguousarray(D * (1.0 + 0.5 * A_uv))
        cl = core.build_cand_list(D, 28)
        rl = core.build_cand_list(D, 60)
        psi_loc, kap_edg, _ = compute_tsplib_local_edge_diagnostics(D, sh, am, cl, k_nn=10)

        def w_fn(task):
            mode, r_i = task
            seed = 610000 + len(inst) * 1000 + r_i
            if mode == "Dist":
                c, _, _ = core.solve_rr(D, sh, am, Tp, cl, rl, bud, seed, 20, 0.04, 1, False)
            elif mode == "MeanTime":
                c, _ = solve_rr_meantime_tsplib(D, T_mean, sh, am, Tp, cl, rl, bud, seed, 20, 0.04)
            else:
                c, _, _ = core.solve_rr(D, sh, am, Tp, cl, rl, bud, seed, 20, 0.04, 1, True)
            return mode, float(c)

        tasks = [(m, r) for r in range(runs) for m in ["Dist", "MeanTime", "ClockTD"]]
        res = {"Dist": [], "MeanTime": [], "ClockTD": []}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m, c in ex.map(w_fn, tasks):
                res[m].append(c)

        ad, amn, atd = np.asarray(res["Dist"]), np.asarray(res["MeanTime"]), np.asarray(res["ClockTD"])
        d_mt_dist = (amn.mean() - ad.mean()) / ad.mean() * 100.0
        d_td_dist = (atd.mean() - ad.mean()) / ad.mean() * 100.0
        d_td_mt = (atd.mean() - amn.mean()) / amn.mean() * 100.0
        p_td_mt = float(stats.mannwhitneyu(atd, amn, alternative="two-sided").pvalue)
        p_mt_dist = float(stats.mannwhitneyu(amn, ad, alternative="two-sided").pvalue)
        rows.append({
            "instance": inst, "n": D.shape[0], "budget_s": bud, "runs": runs,
            "psi_local": round(psi_loc, 4), "kappa_edge": round(kap_edg, 4),
            "dist_mean": round(float(ad.mean()), 2),
            "meantime_mean": round(float(amn.mean()), 2),
            "clocktd_mean": round(float(atd.mean()), 2),
            "delta_meantime_vs_dist_pct": round(d_mt_dist, 3),
            "p_meantime_vs_dist": p_mt_dist,
            "delta_clocktd_vs_dist_pct": round(d_td_dist, 3),
            "delta_clocktd_vs_meantime_pct": round(d_td_mt, 3),
            "p_clocktd_vs_meantime": p_td_mt,
        })
        print(
            f"[S11-D] {inst:8s} (n={D.shape[0]:4d}) | Psi_loc={psi_loc:.3f} K_edg={kap_edg:.2f} | "
            f"MeanTime vs Dist={d_mt_dist:+.2f}% | ClockTD vs MeanTime={d_td_mt:+.2f}% (p={p_td_mt:.3g})"
        )

    df = pd.DataFrame(rows)
    out = BASE_DIR / "results_supp_meantime_ablation.csv"
    df.to_csv(out, index=False)
    print(f"[S11-D] Kaydedildi: {out}")
    return df


# =====================================================================
# 3. S11-A: GERÇEK OSM İSTANBUL AVRUPA YAKASI YOL AĞI (n=20..300)
# =====================================================================

def run_s11a_osm_istanbul(osm, ibb, mapping, workers=14):
    print("\n" + "=" * 88)
    print("[S11-A] GERÇEK YÖNLÜ OSM İSTANBUL YOL AĞI TD-ATSP (2-Aylık Ham Hızlar, n=20..300)")
    print("=" * 88)
    L_slice = 3600.0
    V_async_all = ibb["V_weekday_mean"]
    V_sync_all = road.make_synchronous_speed_table(V_async_all)
    core_mask = (
        (ibb["sensor_lon"] >= 28.65) & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96) & (ibb["sensor_lat"] <= 41.14)
    )

    configs = [
        # (name, n_nodes, t_serv_s, budget_s, runs, do_hk)
        ("ist_osm20",  20,  900.0, 1.0,  30, True),
        ("ist_osm60",  60,  240.0, 3.0,  20, False),
        ("ist_osm120", 120, 120.0, 5.0,  20, False),
        ("ist_osm200", 200, 60.0,  15.0, 15, False),
        ("ist_osm300", 300, 0.0,   25.0, 15, False),
    ]

    rows = []
    for inst_name, n_nodes, t_serv, budget_s, runs, do_hk in configs:
        sel_sens = road.select_sensor_subset(ibb, mapping, n_nodes, region_mask=core_mask, min_sep_m=220.0)
        D_road, path_ctx, _ = road.extract_shortest_paths_edge_lists(mapping, mapping["sens_osm_node"][sel_sens])

        xy = mapping["sens_xy"][sel_sens]
        euc = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        mask_off = ~np.eye(n_nodes, dtype=bool)
        detour_ratio = float(np.median(D_road[mask_off] / np.maximum(euc[mask_off], 1.0)))
        asym_pct = float(np.mean(np.abs(D_road[mask_off] - D_road.T[mask_off]) / np.maximum(D_road[mask_off], 1.0)) * 100.0)

        for regime, V_tbl in [("OSM_Asenkron", V_async_all), ("OSM_Senkron_Kontrol", V_sync_all)]:
            V_path, T_stat = road.build_path_speed_tensor(D_road, path_ctx, None, V_tbl)
            assert road.osm_verify_fifo(D_road, V_path, L_slice, 1000)

            diag_node = road.compute_network_phase_diagnostics(V_tbl[sel_sens])
            cl_t, rl_t = road.osm_build_cand_lists(T_stat, 28, 60)
            cl_d, rl_d = road.osm_build_cand_lists(D_road, 28, 60)
            psi_loc, kap_edg, _ = compute_local_edge_diagnostics_from_speed_tensor(V_path, cl_t, k_nn=10)
            opt_hk = road.osm_held_karp_exact(D_road, V_path, L_slice, t_serv) if do_hk else np.nan

            methods = ["PureStatic_RR", "RDP-MD", "ILS-TD+", "ALNS-TD", "RR[Rad|Dist]", "RR[Rad|MeanTime]", "RR[Rad|TD]", "RR[Ger|TD]"]

            def w_fn(task):
                m_name, r_idx = task
                seed = 710000 + n_nodes * 1000 + (0 if regime == "OSM_Asenkron" else 500) + r_idx
                t_e = core.now() + budget_s
                if m_name == "PureStatic_RR":
                    c, it = osm_solve_pure_static_rr(D_road, V_path, T_stat, L_slice, t_serv, cl_t, rl_t, 20, 0.04, seed, budget_s, t_e)
                elif m_name == "RDP-MD":
                    c, it = road.osm_run_rdp_md(D_road, V_path, L_slice, t_serv, cl_t, seed), 1
                elif m_name == "ILS-TD+":
                    c, it = road.osm_run_ils_td_plus(D_road, V_path, L_slice, t_serv, cl_t, seed, t_e)
                elif m_name == "ALNS-TD":
                    c, it = road.osm_solve_alns_td(D_road, V_path, T_stat, L_slice, t_serv, cl_t, rl_t, 20, 0.08, seed, budget_s, t_e)
                elif m_name == "RR[Rad|Dist]":
                    c, it = road.osm_solve_rr(D_road, V_path, D_road, L_slice, t_serv, cl_d, rl_d, 1, 0, 20, 0.04, seed, budget_s, t_e)
                elif m_name == "RR[Rad|MeanTime]":
                    c, it = road.osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl_t, rl_t, 1, 0, 20, 0.04, seed, budget_s, t_e)
                elif m_name == "RR[Rad|TD]":
                    c, it = road.osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl_t, rl_t, 1, 1, 20, 0.04, seed, budget_s, t_e)
                else:
                    c, it = road.osm_solve_rr(D_road, V_path, T_stat, L_slice, t_serv, cl_t, rl_t, 2, 1, 20, 0.04, seed, budget_s, t_e)
                return m_name, float(c), int(it)

            tasks = [(m, r) for r in range(runs) for m in methods]
            res_c = {m: [] for m in methods}
            res_it = {m: [] for m in methods}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for m_name, c_val, it_val in ex.map(w_fn, tasks):
                    res_c[m_name].append(c_val)
                    res_it[m_name].append(it_val)

            a_ps = np.asarray(res_c["PureStatic_RR"])
            a_dist = np.asarray(res_c["RR[Rad|Dist]"])
            a_mt = np.asarray(res_c["RR[Rad|MeanTime]"])
            a_td = np.asarray(res_c["RR[Rad|TD]"])
            a_ger = np.asarray(res_c["RR[Ger|TD]"])
            a_alns = np.asarray(res_c["ALNS-TD"])
            a_ils = np.asarray(res_c["ILS-TD+"])
            a_rdp = np.asarray(res_c["RDP-MD"])

            def rel_p(a, b):
                d = float((a.mean() - b.mean()) / b.mean() * 100.0)
                p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue) if np.std(a - b) > 1e-9 else 1.0
                return round(d, 3), p

            d_td_ps, p_td_ps = rel_p(a_td, a_ps)
            d_mt_dist, p_mt_dist = rel_p(a_mt, a_dist)
            d_td_mt, p_td_mt = rel_p(a_td, a_mt)
            d_ger_td, p_ger_td = rel_p(a_ger, a_td)
            d_td_alns, p_td_alns = rel_p(a_td, a_alns)
            it_ratio = float(np.mean(res_it["RR[Rad|MeanTime]"]) / max(1.0, np.mean(res_it["RR[Rad|TD]"])))
            hits = lambda arr: int(np.sum(np.abs(arr - opt_hk) <= 1e-3)) if do_hk else -1

            row = {
                "instance": inst_name, "n": n_nodes, "regime": regime,
                "t_serv_s": t_serv, "budget_s": budget_s, "runs": runs,
                "detour_ratio": round(detour_ratio, 3), "asymmetry_pct": round(asym_pct, 2),
                "psi_global": diag_node["psi_async"], "phi_peak_hr": diag_node["phi_peak_hr"],
                "psi_local": round(psi_loc, 4), "kappa_edge": round(kap_edg, 4),
                "opt_hk_s": round(float(opt_hk), 2) if do_hk else np.nan,
                "pure_static_td_s": round(float(a_ps.mean()), 2),
                "rdp_mean_s": round(float(a_rdp.mean()), 2),
                "ilstd_plus_mean_s": round(float(a_ils.mean()), 2),
                "alns_td_mean_s": round(float(a_alns.mean()), 2),
                "rad_dist_mean_s": round(float(a_dist.mean()), 2),
                "rad_meantime_mean_s": round(float(a_mt.mean()), 2),
                "rad_td_mean_s": round(float(a_td.mean()), 2),
                "ger_td_mean_s": round(float(a_ger.mean()), 2),
                "delta_td_vs_purestatic_pct": d_td_ps, "p_td_vs_purestatic": p_td_ps,
                "delta_meantime_vs_dist_pct": d_mt_dist, "p_meantime_vs_dist": p_mt_dist,
                "delta_td_vs_meantime_pct": d_td_mt, "p_td_vs_meantime": p_td_mt,
                "delta_ger_vs_radtd_pct": d_ger_td, "p_ger_vs_radtd": p_ger_td,
                "delta_radtd_vs_alns_pct": d_td_alns, "p_radtd_vs_alns": p_td_alns,
                "iter_ratio_mt_over_td": round(it_ratio, 2),
                "hk_hits_mt": hits(a_mt), "hk_hits_radtd": hits(a_td), "hk_hits_alns": hits(a_alns),
            }
            rows.append(row)
            print(
                f"[S11-A] {inst_name:10s} | {regime:19s} | PureStat={row['pure_static_td_s']:7.1f}s "
                f"MT={row['rad_meantime_mean_s']:7.1f}s TD={row['rad_td_mean_s']:7.1f}s "
                f"(TD vs PS={d_td_ps:+.2f}%, TD vs MT={d_td_mt:+.2f}%, p={p_td_mt:.3g}) "
                f"ALNS={row['alns_td_mean_s']:7.1f}s ILS+={row['ilstd_plus_mean_s']:7.1f}s"
            )

    df_out = pd.DataFrame(rows)
    out_csv = BASE_DIR / "results_supp_osm_istanbul.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"[S11-A] Kaydedildi: {out_csv}")
    return df_out


# =====================================================================
# 4. S11-B1: 24 AYRI TAKVİM GÜNÜ (OCAK & ŞUBAT 2020) DEĞİŞKENLİK ANALİZİ
# =====================================================================

def run_s11b1_multiday_24days(osm, ibb, mapping, workers=14):
    print("\n" + "=" * 88)
    print("[S11-B1] OCAK + ŞUBAT 2020 — 24 AYRI TAKVİM GÜNÜ OSM İSTANBUL DEĞİŞKENLİK (n=200)")
    print("=" * 88)
    L_slice = 3600.0
    n_nodes = 200
    t_serv = 60.0
    budget_s = 5.0
    runs = 5
    core_mask = (
        (ibb["sensor_lon"] >= 28.65) & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96) & (ibb["sensor_lat"] <= 41.14)
    )
    sel_sens = road.select_sensor_subset(ibb, mapping, n_nodes, region_mask=core_mask, min_sep_m=220.0)
    D_r, path_ctx, _ = road.extract_shortest_paths_edge_lists(mapping, mapping["sens_osm_node"][sel_sens])

    rows = []
    daily_V = ibb["daily_V"]
    daily_dates = ibb["daily_dates"]
    daily_dows = ibb["daily_dows"]

    for d_i in range(len(daily_dates)):
        d_str = str(daily_dates[d_i])
        dow = int(daily_dows[d_i])
        day_type = "weekday" if dow < 5 else "weekend"
        month = d_str[:7]
        V_tbl = daily_V[d_i]
        V_path, T_stat = road.build_path_speed_tensor(D_r, path_ctx, None, V_tbl)
        cl, rl = road.osm_build_cand_lists(T_stat, 28, 60)
        psi_loc, kap_edg, _ = compute_local_edge_diagnostics_from_speed_tensor(V_path, cl, k_nn=10)
        diag_n = road.compute_network_phase_diagnostics(V_tbl[sel_sens])

        methods = ["PureStatic_RR", "RR[Rad|MeanTime]", "RR[Rad|TD]", "ALNS-TD"]

        def w_fn(task):
            m_name, r_i = task
            seed = 810000 + d_i * 100 + r_i
            t_e = core.now() + budget_s
            if m_name == "PureStatic_RR":
                c, _ = osm_solve_pure_static_rr(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 20, 0.04, seed, budget_s, t_e)
            elif m_name == "RR[Rad|MeanTime]":
                c, _ = road.osm_solve_rr(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 0, 20, 0.04, seed, budget_s, t_e)
            elif m_name == "RR[Rad|TD]":
                c, _ = road.osm_solve_rr(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 1, 1, 20, 0.04, seed, budget_s, t_e)
            else:
                c, _ = road.osm_solve_alns_td(D_r, V_path, T_stat, L_slice, t_serv, cl, rl, 20, 0.08, seed, budget_s, t_e)
            return m_name, float(c)

        tasks = [(m, r) for r in range(runs) for m in methods]
        res = {m: [] for m in methods}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val in ex.map(w_fn, tasks):
                res[m_name].append(c_val)

        a_ps = np.asarray(res["PureStatic_RR"])
        a_mt = np.asarray(res["RR[Rad|MeanTime]"])
        a_td = np.asarray(res["RR[Rad|TD]"])
        a_al = np.asarray(res["ALNS-TD"])
        d_td_ps = float((a_td.mean() - a_ps.mean()) / a_ps.mean() * 100.0)
        d_mt_ps = float((a_mt.mean() - a_ps.mean()) / a_ps.mean() * 100.0)
        d_td_mt = float((a_td.mean() - a_mt.mean()) / a_mt.mean() * 100.0)
        d_al_mt = float((a_al.mean() - a_mt.mean()) / a_mt.mean() * 100.0)

        rows.append({
            "date": d_str, "month": month, "dow": dow, "day_type": day_type, "n": n_nodes,
            "psi_global": diag_n["psi_async"], "phi_peak_hr": diag_n["phi_peak_hr"],
            "psi_local": round(psi_loc, 4), "kappa_edge": round(kap_edg, 4),
            "pure_static_td_s": round(float(a_ps.mean()), 2),
            "meantime_s": round(float(a_mt.mean()), 2),
            "rad_td_s": round(float(a_td.mean()), 2),
            "alns_td_s": round(float(a_al.mean()), 2),
            "delta_mt_vs_purestatic_pct": round(d_mt_ps, 3),
            "delta_td_vs_purestatic_pct": round(d_td_ps, 3),
            "delta_td_vs_meantime_pct": round(d_td_mt, 3),
            "delta_alns_vs_meantime_pct": round(d_al_mt, 3),
        })
        print(
            f"[S11-B1] {d_str} ({day_type:7s}) | Psi_loc={psi_loc:.3f} K_edg={kap_edg:.2f} | "
            f"TD vs PureStat={d_td_ps:+.2f}% | TD vs MT={d_td_mt:+.2f}% | ALNS vs MT={d_al_mt:+.2f}%"
        )

    df_d = pd.DataFrame(rows)
    out = BASE_DIR / "results_supp_osm_multiday_24days.csv"
    df_d.to_csv(out, index=False)
    print(f"[S11-B1] Kaydedildi: {out}")
    return df_d


# =====================================================================
# 5. S11-B2: 2B ÖNGÖRÜCÜ SINIR YÜZEYİ & KARAR KURALI (LOOCV R^2)
# =====================================================================

def run_s11b2_predictive_boundary(osm, ibb, mapping, workers=14):
    print("\n" + "=" * 88)
    print("[S11-B2] 2B ÖNGÖRÜCÜ SINIR YÜZEYİ (Psi_local × kappa_edge) & LOOCV R^2 KARAR KURALI")
    print("=" * 88)
    rows = []

    # A) TSPLIB pcb442 üzerinde 4x4 = 16 hücreli kontrollü Faz Ölçeği (phi) × Genlik (alpha) ızgarası
    D_ts, P_ts = core.load_coords_and_dist("pcb442")
    sh_base, _, Tp_ts = core.build_td_params(D_ts, P_ts, 1.0)
    cl_ts = core.build_cand_list(D_ts, 28)
    rl_ts = core.build_cand_list(D_ts, 60)

    for phi_mult in [0.0, 0.25, 0.50, 1.00]:
        sh_cur = np.ascontiguousarray(sh_base * phi_mult)
        for alpha_val in [0.0, 0.5, 1.0, 2.0]:
            _, am_cur, _ = core.build_td_params(D_ts, P_ts, alpha_val)
            A_uv = 0.5 * (am_cur[:, None] + am_cur[None, :])
            T_mean = np.ascontiguousarray(D_ts * (1.0 + 0.5 * A_uv))
            psi_loc, kap_edg, prod = compute_tsplib_local_edge_diagnostics(D_ts, sh_cur, am_cur, cl_ts, k_nn=10)
            # Global (düğüm-bazlı) faz ayrışması da karşılaştırma için kaydedilir
            Z_g = 8
            g_v = np.array([0.5 + 0.5 * math.sin(2.0 * math.pi * (k + 0.5) / Z_g) for k in range(Z_g)], dtype=np.float64)
            tg = np.linspace(0.0, 1.0, 16, endpoint=False)
            M_g = np.empty((len(sh_cur), 16), dtype=np.float64)
            for u_i in range(len(sh_cur)):
                idx_g = np.floor((tg + sh_cur[u_i]) * Z_g).astype(int) % Z_g
                M_g[u_i, :] = 1.0 / (1.0 + am_cur[u_i] * g_v[idx_g])
            Mc_g = M_g - np.mean(M_g, axis=1, keepdims=True)
            nm_g = np.linalg.norm(Mc_g, axis=1, keepdims=True)
            if np.all(nm_g < 1e-8):
                psi_glob = 0.0
            else:
                Mn_g = Mc_g / np.maximum(nm_g, 1e-9)
                Cg = np.clip(Mn_g @ Mn_g.T, -1.0, 1.0)
                iu_g = np.triu_indices(len(sh_cur), k=1)
                psi_glob = float(1.0 - np.mean(Cg[iu_g]))
            bud = 4.0
            runs = 10

            def w_ts(task):
                m_name, r_i = task
                seed = 850000 + int(phi_mult * 100) * 100 + int(alpha_val * 10) * 10 + r_i
                if m_name == "MeanTime":
                    c, _ = solve_rr_meantime_tsplib(D_ts, T_mean, sh_cur, am_cur, Tp_ts, cl_ts, rl_ts, bud, seed, 20, 0.04)
                else:
                    c, _, _ = core.solve_rr(D_ts, sh_cur, am_cur, Tp_ts, cl_ts, rl_ts, bud, seed, 20, 0.04, 1, True)
                return m_name, float(c)

            tasks = [(m, r) for r in range(runs) for m in ["MeanTime", "ClockTD"]]
            res = {"MeanTime": [], "ClockTD": []}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for m_name, c_val in ex.map(w_ts, tasks):
                    res[m_name].append(c_val)
            amt, atd = np.asarray(res["MeanTime"]), np.asarray(res["ClockTD"])
            d_pct = float((atd.mean() - amt.mean()) / amt.mean() * 100.0)
            p_val = float(stats.mannwhitneyu(atd, amt, alternative="two-sided").pvalue) if np.std(atd - amt) > 1e-9 else 1.0
            rows.append({
                "domain": "TSPLIB_pcb442", "instance_id": f"pcb442_phi{phi_mult:.2f}_a{alpha_val:.1f}",
                "n": 442, "psi_local": round(psi_loc, 4), "psi_global": round(psi_glob, 4),
                "kappa_edge": round(kap_edg, 4),
                "psi_x_kappa": round(prod, 4), "psi_glob_x_kappa": round(psi_glob * kap_edg, 4),
                "meantime_mean": round(float(amt.mean()), 2),
                "clocktd_mean": round(float(atd.mean()), 2),
                "delta_td_vs_meantime_pct": round(d_pct, 3),
                "p_val": p_val,
            })
            print(f"[S11-B2] pcb442 phi={phi_mult:.2f} a={alpha_val:.1f} | Psi_loc={psi_loc:.3f} K_edg={kap_edg:.2f} Prod={prod:.3f} -> Delta={d_pct:+.2f}% (p={p_val:.3g})")

    # B) Gerçek OSM İstanbul n=300 üzerinde 3x3 = 9 hücreli (Faz Karışımı lambda × Tıkanıklık Şiddeti gamma) ızgarası + 3 gerçek gün
    core_mask = (
        (ibb["sensor_lon"] >= 28.65) & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96) & (ibb["sensor_lat"] <= 41.14)
    )
    sel300 = road.select_sensor_subset(ibb, mapping, 300, region_mask=core_mask, min_sep_m=220.0)
    D300, ctx300, _ = road.extract_shortest_paths_edge_lists(mapping, mapping["sens_osm_node"][sel300])
    V_wd = ibb["V_weekday_mean"]
    V_max = np.max(V_wd, axis=1, keepdims=True)
    anom = (V_max / np.maximum(V_wd, 5.0)) - 1.0

    osm_cases = []
    for lam in [0.0, 0.5, 1.0]:
        for gamma in [1.0, 2.0, 3.0]:
            V_a = np.clip(V_max / (1.0 + gamma * anom), 4.0, 120.0)
            V_s = road.make_synchronous_speed_table(V_a)
            V_mix = (1.0 - lam) * V_s + lam * V_a
            osm_cases.append((f"osm300_lam{lam:.1f}_g{gamma:.1f}", V_mix))

    # 3 gerçek takvim günü (yoğun hafta içi, tipik hafta içi, sakin hafta sonu)
    kaps_all = [road.compute_network_phase_diagnostics(ibb["daily_V"][i][sel300])["kappa_amp"] for i in range(len(ibb["daily_dates"]))]
    for tag, idx_d in [("osm300_day_busy", int(np.argmax(kaps_all))), ("osm300_day_med", int(np.argsort(kaps_all)[len(kaps_all) // 2])), ("osm300_day_quiet", int(np.argmin(kaps_all)))]:
        osm_cases.append((f"{tag}_{ibb['daily_dates'][idx_d]}", ibb["daily_V"][idx_d]))

    for cid, V_tbl in osm_cases:
        Vp, Ts = road.build_path_speed_tensor(D300, ctx300, None, V_tbl)
        cl, rl = road.osm_build_cand_lists(Ts, 28, 60)
        psi_loc, kap_edg, prod = compute_local_edge_diagnostics_from_speed_tensor(Vp, cl, k_nn=10)
        psi_glob = float(road.compute_network_phase_diagnostics(V_tbl[sel300])["psi_async"])
        bud = 8.0
        runs = 8

        def w_os(task):
            m_name, r_i = task
            seed = 860000 + abs(hash(cid)) % 50000 + r_i
            t_e = core.now() + bud
            if m_name == "MeanTime":
                c, _ = road.osm_solve_rr(D300, Vp, Ts, 3600.0, 0.0, cl, rl, 1, 0, 20, 0.04, seed, bud, t_e)
            else:
                c, _ = road.osm_solve_rr(D300, Vp, Ts, 3600.0, 0.0, cl, rl, 1, 1, 20, 0.04, seed, bud, t_e)
            return m_name, float(c)

        tasks = [(m, r) for r in range(runs) for m in ["MeanTime", "ClockTD"]]
        res = {"MeanTime": [], "ClockTD": []}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val in ex.map(w_os, tasks):
                res[m_name].append(c_val)
        amt, atd = np.asarray(res["MeanTime"]), np.asarray(res["ClockTD"])
        d_pct = float((atd.mean() - amt.mean()) / amt.mean() * 100.0)
        p_val = float(stats.mannwhitneyu(atd, amt, alternative="two-sided").pvalue) if np.std(atd - amt) > 1e-9 else 1.0
        rows.append({
            "domain": "OSM_Istanbul_300", "instance_id": cid,
            "n": 300, "psi_local": round(psi_loc, 4), "psi_global": round(psi_glob, 4),
            "kappa_edge": round(kap_edg, 4),
            "psi_x_kappa": round(prod, 4), "psi_glob_x_kappa": round(psi_glob * kap_edg, 4),
            "meantime_mean": round(float(amt.mean()), 2),
            "clocktd_mean": round(float(atd.mean()), 2),
            "delta_td_vs_meantime_pct": round(d_pct, 3),
            "p_val": p_val,
        })
        print(f"[S11-B2] {cid:28s} | Psi_loc={psi_loc:.3f} K_edg={kap_edg:.2f} Prod={prod:.3f} -> Delta={d_pct:+.2f}% (p={p_val:.3g})")

    df_s = pd.DataFrame(rows)
    out_s = BASE_DIR / "results_supp_boundary_2d_surface.csv"
    df_s.to_csv(out_s, index=False)

    # Birleşik ve alan-bazlı öngörücü regresyon + LOOCV R^2
    reg_rows = []
    for sub_lbl, sub, col_x in [
        ("combined_all_28", df_s, "psi_x_kappa"),
        ("tsplib_pcb442_16", df_s[df_s["domain"] == "TSPLIB_pcb442"], "psi_x_kappa"),
        ("osm_istanbul_300_12", df_s[df_s["domain"] == "OSM_Istanbul_300"], "psi_x_kappa"),
        ("combined_global_28", df_s, "psi_glob_x_kappa"),
    ]:
        y = sub["delta_td_vs_meantime_pct"].values
        x = sub[col_x].values
        rp, pp = stats.pearsonr(x, y)
        rs, ps = stats.spearmanr(x, y)
        X1 = np.column_stack([np.ones(len(y)), x])
        b1, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
        yhat = X1 @ b1
        r2_in = float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
        loo = np.empty_like(y)
        for i in range(len(y)):
            m_tr = np.arange(len(y)) != i
            bi, _, _, _ = np.linalg.lstsq(X1[m_tr], y[m_tr], rcond=None)
            loo[i] = float(X1[i] @ bi)
        r2_loo = float(1.0 - np.sum((y - loo) ** 2) / np.sum((y - y.mean()) ** 2))
        rmse_loo = float(np.sqrt(np.mean((y - loo) ** 2)))
        theta_1pct = float((-1.0 - b1[0]) / b1[1]) if abs(b1[1]) > 1e-9 else np.nan
        reg_rows.append({
            "subset": sub_lbl, "n_instances": len(y),
            "pearson_r": round(float(rp), 4), "pearson_p": float(pp),
            "spearman_r": round(float(rs), 4), "spearman_p": float(ps),
            "ols_b0": round(float(b1[0]), 4), "ols_b1": round(float(b1[1]), 4),
            "r2_in_sample": round(r2_in, 4), "r2_loocv": round(r2_loo, 4),
            "rmse_loocv_pct": round(rmse_loo, 4),
            "theta_for_minus1pct_gain": round(theta_1pct, 4),
        })

    df_reg = pd.DataFrame(reg_rows)
    out_r = BASE_DIR / "results_supp_boundary_regression.csv"
    df_reg.to_csv(out_r, index=False)
    print("\n[S11-B2] Öngörücü Karar Kuralı Özeti:")
    print(df_reg.to_string(index=False))
    return df_s, df_reg


# =====================================================================
# 6. S11-C: 60 SANİYELİK EŞİT UZUN BÜTÇE YAKINSAMA (OSM + 3 BÜYÜK TSPLIB)
# =====================================================================

def run_s11c_long_budget_60s(osm, ibb, mapping, workers=14):
    print("\n" + "=" * 88)
    print("[S11-C] 60 SANİYELİK EŞİT UZUN BÜTÇE YAKINSAMA (ist_osm200, ist_osm300, pr1002, d1291, rl1323)")
    print("=" * 88)
    rows = []
    core_mask = (
        (ibb["sensor_lon"] >= 28.65) & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96) & (ibb["sensor_lat"] <= 41.14)
    )

    for inst_name, n_nodes, t_serv in [("ist_osm200", 200, 60.0), ("ist_osm300", 300, 0.0)]:
        sel = road.select_sensor_subset(ibb, mapping, n_nodes, region_mask=core_mask, min_sep_m=220.0)
        D_r, ctx, _ = road.extract_shortest_paths_edge_lists(mapping, mapping["sens_osm_node"][sel])
        V_path, T_stat = road.build_path_speed_tensor(D_r, ctx, None, ibb["V_weekday_mean"])
        cl, rl = road.osm_build_cand_lists(T_stat, 28, 60)
        bud = 60.0
        runs = 10
        methods = ["RR[Rad|MeanTime]", "RR[Rad|TD]", "RR[Ger|TD]", "ILS-TD+", "ALNS-TD"]

        def w_o(task):
            m_name, r_i = task
            seed = 930000 + n_nodes * 100 + r_i
            t_e = core.now() + bud
            if m_name == "RR[Rad|MeanTime]":
                c, _ = road.osm_solve_rr(D_r, V_path, T_stat, 3600.0, t_serv, cl, rl, 1, 0, 20, 0.04, seed, bud, t_e)
            elif m_name == "RR[Rad|TD]":
                c, _ = road.osm_solve_rr(D_r, V_path, T_stat, 3600.0, t_serv, cl, rl, 1, 1, 20, 0.04, seed, bud, t_e)
            elif m_name == "RR[Ger|TD]":
                c, _ = road.osm_solve_rr(D_r, V_path, T_stat, 3600.0, t_serv, cl, rl, 2, 1, 20, 0.04, seed, bud, t_e)
            elif m_name == "ILS-TD+":
                c, _ = road.osm_run_ils_td_plus(D_r, V_path, 3600.0, t_serv, cl, seed, t_e)
            else:
                c, _ = road.osm_solve_alns_td(D_r, V_path, T_stat, 3600.0, t_serv, cl, rl, 20, 0.08, seed, bud, t_e)
            return m_name, float(c)

        tasks = [(m, r) for r in range(runs) for m in methods]
        res = {m: [] for m in methods}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val in ex.map(w_o, tasks):
                res[m_name].append(c_val)

        amt, atd, ager, ails, aal = (np.asarray(res[k]) for k in methods)
        d_td_mt = float((atd.mean() - amt.mean()) / amt.mean() * 100.0)
        p_td_mt = float(stats.mannwhitneyu(atd, amt, alternative="two-sided").pvalue)
        d_ger_al = float((ager.mean() - aal.mean()) / aal.mean() * 100.0)
        p_ger_al = float(stats.mannwhitneyu(ager, aal, alternative="two-sided").pvalue)
        rows.append({
            "domain": "OSM_Istanbul", "instance": inst_name, "n": n_nodes, "budget_s": bud, "runs": runs,
            "metric": "drive_seconds",
            "stat_or_mt_mean": round(float(amt.mean()), 2),
            "rad_td_mean": round(float(atd.mean()), 2),
            "ger_td_mean": round(float(ager.mean()), 2),
            "ilstd_plus_mean": round(float(ails.mean()), 2),
            "alns_td_mean": round(float(aal.mean()), 2),
            "delta_td_vs_stat_pct": round(d_td_mt, 3), "p_td_vs_stat": p_td_mt,
            "delta_ger_vs_alns_pct": round(d_ger_al, 3), "p_ger_vs_alns": p_ger_al,
        })
        print(
            f"[S11-C] {inst_name:10s} (60s) | MT={amt.mean():.1f}s RadTD={atd.mean():.1f}s ({d_td_mt:+.2f}%, p={p_td_mt:.3g}) "
            f"GerTD={ager.mean():.1f}s ALNS={aal.mean():.1f}s (Ger-ALNS={d_ger_al:+.2f}%, p={p_ger_al:.3g}) ILS+={ails.mean():.1f}s"
        )

    # 3 En Büyük TSPLIB (pr1002, d1291, rl1323) — 60s
    lb_map = {"pr1002": 259045.0, "d1291": 50801.0, "rl1323": 270199.0}
    for m_id in ["pr1002", "d1291", "rl1323"]:
        D, P = core.load_coords_and_dist(m_id)
        sh, am, Tp = core.build_td_params(D, P, 1.0)
        A_uv = 0.5 * (am[:, None] + am[None, :])
        T_mean = np.ascontiguousarray(D * (1.0 + 0.5 * A_uv))
        cl = core.build_cand_list(D, 28)
        rl = core.build_cand_list(D, 60)
        lb = lb_map[m_id] * (1.0 + float(np.min(am)) * (math.sin(math.pi / 16.0) ** 2))
        bud = 60.0
        runs = 10
        methods = ["RR[Rad|MeanTime]", "RR[Rad|TD]", "RR[Ger|TD]", "ALNS-TD"]

        def w_t(task):
            m_name, r_i = task
            seed = 940000 + len(m_id) * 1000 + r_i
            if m_name == "RR[Rad|MeanTime]":
                c, _ = solve_rr_meantime_tsplib(D, T_mean, sh, am, Tp, cl, rl, bud, seed, 20, 0.04)
            elif m_name == "RR[Rad|TD]":
                c, _, _ = core.solve_rr(D, sh, am, Tp, cl, rl, bud, seed, 20, 0.04, 1, True)
            elif m_name == "RR[Ger|TD]":
                c, _, _ = core.solve_rr(D, sh, am, Tp, cl, rl, bud, seed, 20, 0.04, 2, True)
            else:
                c, _, _ = alns_mod.solve_alns_td_tsplib(D, sh, am, Tp, cl, rl, bud, seed, 20, 0.08)
            return m_name, (float(c) / lb - 1.0) * 100.0

        tasks = [(m, r) for r in range(runs) for m in methods]
        res = {m: [] for m in methods}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, g_val in ex.map(w_t, tasks):
                res[m_name].append(g_val)
        amt, atd, ager, aal = (np.asarray(res[k]) for k in methods)
        d_td_mt = float(((100.0 + atd.mean()) - (100.0 + amt.mean())) / (100.0 + amt.mean()) * 100.0)
        p_td_mt = float(stats.mannwhitneyu(atd, amt, alternative="two-sided").pvalue)
        d_ger_al = float(((100.0 + ager.mean()) - (100.0 + aal.mean())) / (100.0 + aal.mean()) * 100.0)
        p_ger_al = float(stats.mannwhitneyu(ager, aal, alternative="two-sided").pvalue)
        rows.append({
            "domain": "TSPLIB_PhaseShifted", "instance": m_id, "n": P.shape[0], "budget_s": bud, "runs": runs,
            "metric": "pct_above_LB",
            "stat_or_mt_mean": round(float(amt.mean()), 2),
            "rad_td_mean": round(float(atd.mean()), 2),
            "ger_td_mean": round(float(ager.mean()), 2),
            "ilstd_plus_mean": np.nan,
            "alns_td_mean": round(float(aal.mean()), 2),
            "delta_td_vs_stat_pct": round(d_td_mt, 3), "p_td_vs_stat": p_td_mt,
            "delta_ger_vs_alns_pct": round(d_ger_al, 3), "p_ger_vs_alns": p_ger_al,
        })
        print(
            f"[S11-C] {m_id:10s} (60s) | MT={amt.mean():.2f}% RadTD={atd.mean():.2f}% ({d_td_mt:+.2f}%, p={p_td_mt:.3g}) "
            f"GerTD={ager.mean():.2f}% ALNS={aal.mean():.2f}% (Ger-ALNS={d_ger_al:+.2f}%, p={p_ger_al:.3g})"
        )

    df_c = pd.DataFrame(rows)
    out = BASE_DIR / "results_supp_long_budget_60s.csv"
    df_c.to_csv(out, index=False)
    print(f"[S11-C] Kaydedildi: {out}")
    return df_c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "s11d", "s11a", "s11b1", "s11b2", "s11c"])
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    warmup_all_numba()
    if args.stage in ("all", "s11d"):
        run_s11d_meantime_ablation(workers=args.workers)

    if args.stage in ("all", "s11a", "s11b1", "s11b2", "s11c"):
        osm = road.load_istanbul_osm_roadnet()
        ibb = road.load_ibb_two_months()
        mapping = road.precompute_osm_road_mapping(osm, ibb)
        if args.stage in ("all", "s11a"):
            run_s11a_osm_istanbul(osm, ibb, mapping, workers=args.workers)
        if args.stage in ("all", "s11b1"):
            run_s11b1_multiday_24days(osm, ibb, mapping, workers=args.workers)
        if args.stage in ("all", "s11b2"):
            run_s11b2_predictive_boundary(osm, ibb, mapping, workers=args.workers)
        if args.stage in ("all", "s11c"):
            run_s11c_long_budget_60s(osm, ibb, mapping, workers=args.workers)

    print(f"\n[BİTTİ] Stage={args.stage}, süre={(time.time() - t0) / 60.0:.2f} dk")
