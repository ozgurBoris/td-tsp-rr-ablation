#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
TD-TSP (v2) YAYIMLANMIŞ STANDART LİTERATÜR KIYASLAMA DENEYİ (td_rr_v2_std_bench.py)
================================================================================
Danışman geri bildirimi (Madde 2 ve Madde 5) doğrultusunda, literatürde
yayımlanmış GERÇEK standart TD-TSP kıyaslama örnekleri ve kanıtlanmış kesin
optimumları üzerinde (Lera-Romero, Miranda-Bront & Soulignac, 2022, INFORMS JOC
resmi arşivi: gleraromero/tdtsptw) doğrudan değerlendirme yapar:

  1. Suite A — Adamo, Ghiani & Guerriero (2020, Computers & Operations Research)
     Saf TD-TSP (Zaman Penceresiz, 3 Yol Kümesi x 73 Zaman Dilimi) Örnekleri:
     n in {15, 20, 25, 30, 35, 40} x 12 tabakalı örnek (J in {70,80,90} x
     Desen {A,B} x Tip {A,B}) = 72 gerçek örnek x 10 koşu.
     Karşılaştırma: Lera-Romero vd. (2022) yayımlanmış KANITLANMIŞ KESİN
     OPTİMUM (OPT_pub) değerleri.

  2. Suite B — Cordeau, Ghiani & Guerriero (2014, Transportation Science)
     Orijinal Saf TD-TSP (3 Yol Kümesi x 3 Zaman Dilimi) Örnekleri:
     n in {15, 20, 25, 30, 35, 40} x 12 tabakalı örnek (D in {70,85,98} x
     Desen {A,B} x Tip {A,C}) = 72 gerçek örnek x 10 koşu.
     Karşılaştırma: n in {15, 20} için Held-Karp kesin optimumu (OPT_HK) ve
     tüm n in {15..40} için Cordeau vd. (2014) yayımlanmış referans turları (BKS_CGG).

  3. Ayrıca 7 resmi TSPLIB .opt.tour dosyasıyla (eil51, berlin52, kroA100,
     ch150, a280, pcb442, pr1002) results_supp_ref_bounds.csv dosyasını günceller.
================================================================================
"""

import os
import sys
import csv
import json
import math
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from scipy import stats

from td_rr_v2 import (
    SCRIPT_DIR, DEV_INSTANCES, TEST_INSTANCES,
    RUIN_RADIAL, RUIN_TENSION, K_LS, K_CAND, K_RAD, OPT_STATIC,
    Tee, prepare_instance, build_cand_list, solve_rr, td_tour_cost,
    _reverse, apply_oropt, now, a12, holm, mwu_p, rel_diff_ci
)

BENCH_DIR = os.path.join(SCRIPT_DIR, "instances", "standard_benchmarks")
ADAMO_DIR = os.path.join(BENCH_DIR, "adamo_2020")
CGG_DIR = os.path.join(BENCH_DIR, "cordeau_2014")
WORKERS = 15


# ==============================================================================
# 1. RESMİ IGP (ICHOUA VD. 2003) SEYAHAT SÜRESİ ÇEKİRDEĞİ (checker.py İLE BİREBİR)
# ==============================================================================
@njit(nogil=True, cache=False)
def igp_edge_tt(u, v, t0, D, C, z_ends, cspeeds):
    """
    gleraromero/tdtsptw/checker/checker.py ile birebir aynı Ichoua vd. (2003)
    parçalı-sabit hız (küme c = C[u, v], zaman dilimleri z_ends) seyahat süresi.
    """
    rem = D[u, v]
    if rem <= 1e-12:
        return 0.0
    c = C[u, v]
    nz = z_ends.shape[0]
    # İkili arama ile t0 anını içeren dilim k'yı O(log Z) sürede bul
    lo = 0
    hi = nz - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if t0 > z_ends[mid]:
            lo = mid + 1
        else:
            hi = mid
    k = lo
    t = t0
    while True:
        spd = cspeeds[c, k]
        nxt = t + rem / spd
        if nxt <= z_ends[k] + 1e-9 or k + 1 == nz:
            return nxt - t0
        rem -= spd * (z_ends[k] - t)
        t = z_ends[k]
        k += 1


@njit(nogil=True, cache=False)
def igp_tour_cost(tour, D, C, z_ends, cspeeds):
    n = tour.shape[0]
    t = 0.0
    for i in range(n):
        u = tour[i]
        v = tour[i + 1] if i + 1 < n else tour[0]
        t += igp_edge_tt(u, v, t, D, C, z_ends, cspeeds)
    return t


@njit(nogil=True, cache=False)
def igp_compute_arr_from(tour, arr, start, D, C, z_ends, cspeeds):
    n = tour.shape[0]
    t = arr[start]
    for k in range(start, n):
        u = tour[k]
        v = tour[k + 1] if k + 1 < n else tour[0]
        t += igp_edge_tt(u, v, t, D, C, z_ends, cspeeds)
        arr[k + 1] = t


@njit(nogil=True, cache=False)
def igp_td_nn_tour(D, C, z_ends, cspeeds):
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
                dt = igp_edge_tt(u, v, t, D, C, z_ends, cspeeds)
                if dt < best_dt:
                    best_dt = dt
                    best_v = v
        tour[step] = best_v
        vis[best_v] = 1
        t += best_dt
        u = best_v
    return tour


@njit(nogil=True, cache=False)
def igp_held_karp_exact(D, C, z_ends, cspeeds):
    """FIFO altında genel IGP küme-hız modeli için kesin global TD-TSP optimumu."""
    n = D.shape[0]
    m = n - 1
    num_masks = 1 << m
    INF = 1e300
    dp = np.full((num_masks, m), INF, dtype=np.float64)
    for i in range(m):
        dp[1 << i, i] = igp_edge_tt(0, i + 1, 0.0, D, C, z_ends, cspeeds)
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
                t1 = t0 + igp_edge_tt(u, j + 1, t0, D, C, z_ends, cspeeds)
                nm = mask | lsb
                if t1 < dp[nm, j]:
                    dp[nm, j] = t1
                rem ^= lsb
    best = INF
    for i in range(m):
        t0 = dp[full, i]
        if t0 < INF * 0.5:
            tot = t0 + igp_edge_tt(i + 1, 0, t0, D, C, z_ends, cspeeds)
            if tot < best:
                best = tot
    return best


# ==============================================================================
# 2. AYNI 3x2 R&R ÇÖZÜCÜSÜNÜN GENEL IGP ÇEKİRDEĞİ ÜZERİNDEKİ BİREBİR UYGULAMASI
# ==============================================================================
@njit(nogil=True, cache=False)
def igp_tension_and_arr(cn, cp, D, C, z_ends, cspeeds, cand_list):
    n = D.shape[0]
    arr_t = np.zeros(n, dtype=np.float64)
    dt_edge = np.zeros(n, dtype=np.float64)
    tau = np.zeros(n, dtype=np.float64)
    u = 0
    t_cur = 0.0
    for _ in range(n):
        v = cn[u]
        arr_t[u] = t_cur
        dt = igp_edge_tt(u, v, t_cur, D, C, z_ends, cspeeds)
        dt_edge[u] = dt
        t_cur += dt
        u = v
    for u in range(n):
        p = cp[u]
        s = cn[u]
        ls = 0.5 * (D[u, cand_list[u, 0]] + D[u, cand_list[u, 1]]) + 1.0
        dt_ps = igp_edge_tt(p, s, arr_t[p], D, C, z_ends, cspeeds)
        detour = (dt_edge[p] + dt_edge[u]) - dt_ps
        if detour < 0.0:
            detour = 0.0
        tau[u] = (detour + 0.25 * (dt_edge[p] + dt_edge[u])) / ls
    return t_cur, arr_t, tau, dt_edge


@njit(nogil=True, cache=False)
def igp_select_center(tau, removed, use_tension):
    n = tau.shape[0]
    if not use_tension or np.random.rand() < 0.08:
        while True:
            u = np.random.randint(0, n)
            if removed[u] == 0:
                return u
    best_u = -1
    best_val = -1.0
    for _ in range(12):
        u = np.random.randint(0, n)
        if removed[u] == 0 and tau[u] > best_val:
            best_val = tau[u]
            best_u = u
    if best_u == -1:
        for u in range(n):
            if removed[u] == 0:
                return u
    return best_u


@njit(nogil=True, cache=False)
def igp_solve_rr(D, C, z_ends, cspeeds, v_max, cand_list, rad_list, time_limit, seed, mmax, dev0, ruin_mode, conn_td):
    np.random.seed(seed)
    t_start = now()
    deadline = t_start + time_limit
    n = D.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]
    inv_vmax = 1.0 / v_max
    cur = igp_td_nn_tour(D, C, z_ends, cspeeds)
    cn = np.empty(n, dtype=np.int64)
    cp = np.empty(n, dtype=np.int64)
    wn = np.empty(n, dtype=np.int64)
    wp = np.empty(n, dtype=np.int64)
    w_arr = np.empty(n, dtype=np.float64)
    w_dt = np.empty(n, dtype=np.float64)
    removed = np.zeros(n, dtype=np.uint8)
    edge_seen = np.zeros(n, dtype=np.int64)
    rem = np.empty(mmax + 1, dtype=np.int64)
    cand_tour = np.empty(n, dtype=np.int64)
    for i in range(n):
        u = cur[i]
        cn[u] = cur[(i + 1) % n]
        cp[u] = cur[(i - 1) % n]
    best_len, arr_t, tau, dt_edge = igp_tension_and_arr(cn, cp, D, C, z_ends, cspeeds, cand_list)
    cur_tour = np.empty(n, dtype=np.int64)
    u = 0
    for i in range(n):
        cur_tour[i] = u
        u = cn[u]
    best_tour = cur_tour.copy()
    dev = dev0
    it = 0
    stamp = 0
    while True:
        it += 1
        if (it & 63) == 0:
            t_now = now()
            if t_now >= deadline:
                break
            prog = min(1.0, (t_now - t_start) / time_limit)
            dev = dev0 * (1.0 - prog)
        for i in range(n):
            wn[i] = cn[i]
            wp[i] = cp[i]
            w_arr[i] = arr_t[i]
            w_dt[i] = dt_edge[i]
        m = np.random.randint(2, mmax + 1)
        c0 = igp_select_center(tau, removed, ruin_mode == 2)
        rem[0] = c0
        removed[c0] = 1
        cnt = 1
        if ruin_mode == 2:
            if np.random.rand() < 0.25 and m >= 4:
                u_nx = wn[c0]
                if removed[u_nx] == 0:
                    removed[u_nx] = 1
                    rem[cnt] = u_nx
                    cnt += 1
                u_pv = wp[c0]
                if cnt < m and removed[u_pv] == 0:
                    removed[u_pv] = 1
                    rem[cnt] = u_pv
                    cnt += 1
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    if j < (m * 2) // 3 or tau[v] >= tau[c0] * 0.50 or np.random.rand() < 0.50:
                        removed[v] = 1
                        rem[cnt] = v
                        cnt += 1
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1
        elif ruin_mode == 1:
            for j in range(KR):
                if cnt >= m:
                    break
                v = rad_list[c0, j]
                if removed[v] == 0:
                    removed[v] = 1
                    rem[cnt] = v
                    cnt += 1
        else:
            for _ in range(m - 1):
                u_rnd = igp_select_center(tau, removed, False)
                removed[u_rnd] = 1
                rem[cnt] = u_rnd
                cnt += 1
        for r in range(cnt):
            u = rem[r]
            p = wp[u]
            s = wn[u]
            wn[p] = s
            wp[s] = p
            if conn_td:
                w_dt[p] = igp_edge_tt(p, s, w_arr[p], D, C, z_ends, cspeeds)
        forbid_c0_old = np.random.rand() < 0.50
        old_p0 = cp[c0]
        old_s0 = cn[c0]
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
                        if conn_td:
                            raw_dl = (D[p, c] + D[c, v]) * inv_vmax - w_dt[p]
                            if raw_dl < best_d:
                                tp = w_arr[p]
                                dt_pc = igp_edge_tt(p, c, tp, D, C, z_ends, cspeeds)
                                tc = tp + dt_pc
                                dt_cv = igp_edge_tt(c, v, tc, D, C, z_ends, cspeeds)
                                dl = dt_pc + dt_cv - w_dt[p]
                                if dl < best_d:
                                    best_d = dl
                                    ba, bb = p, v
                                    best_tc = tc
                                    best_dt_ac = dt_pc
                                    best_dt_cb = dt_cv
                        else:
                            dl = D[p, c] + D[c, v] - D[p, v]
                            if dl < best_d:
                                best_d = dl
                                ba, bb = p, v
                if edge_seen[v] != stamp:
                    edge_seen[v] = stamp
                    s = wn[v]
                    if not (forbid_c0_old and c == c0 and v == old_p0 and s == old_s0):
                        if conn_td:
                            raw_dl = (D[v, c] + D[c, s]) * inv_vmax - w_dt[v]
                            if raw_dl < best_d:
                                tv = w_arr[v]
                                dt_vc = igp_edge_tt(v, c, tv, D, C, z_ends, cspeeds)
                                tc2 = tv + dt_vc
                                dt_cs = igp_edge_tt(c, s, tc2, D, C, z_ends, cspeeds)
                                dl = dt_vc + dt_cs - w_dt[v]
                                if dl < best_d:
                                    best_d = dl
                                    ba, bb = v, s
                                    best_tc = tc2
                                    best_dt_ac = dt_vc
                                    best_dt_cb = dt_cs
                        else:
                            dl = D[v, c] + D[c, s] - D[v, s]
                            if dl < best_d:
                                best_d = dl
                                ba, bb = v, s
            if ba < 0:
                bv, bdist = -1, 1e30
                for v in range(n):
                    if removed[v] == 0 and D[c, v] < bdist:
                        bdist = D[c, v]
                        bv = v
                ba, bb = wp[bv], bv
                if conn_td:
                    best_dt_ac = igp_edge_tt(ba, c, w_arr[ba], D, C, z_ends, cspeeds)
                    best_tc = w_arr[ba] + best_dt_ac
                    best_dt_cb = igp_edge_tt(c, bb, best_tc, D, C, z_ends, cspeeds)
            wn[ba] = c
            wp[c] = ba
            wn[c] = bb
            wp[bb] = c
            if conn_td:
                w_arr[c] = best_tc
                w_dt[ba] = best_dt_ac
                w_dt[c] = best_dt_cb
            removed[c] = 0
        changed = False
        for r in range(cnt):
            u_chk = rem[r]
            if wn[u_chk] != cn[u_chk] or wp[u_chk] != cp[u_chk]:
                changed = True
                break
        if not changed:
            continue
        u = 0
        for i in range(n):
            cand_tour[i] = u
            u = wn[u]
        f = igp_tour_cost(cand_tour, D, C, z_ends, cspeeds)
        if f <= best_len * (1.0 + dev):
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            _, arr_t, tau, dt_edge = igp_tension_and_arr(cn, cp, D, C, z_ends, cspeeds, cand_list)
            if f < best_len - 1e-9:
                best_len = f
                best_tour = cand_tour.copy()
    return best_len, it, best_tour


# ==============================================================================
# 3. ILS-TD+ VE MALANDRAKİ-DİAL RDP-MD (GENEL IGP ÇEKİRDEĞİ ÜZERİNDE)
# ==============================================================================
@njit(nogil=True, cache=False)
def igp_eval_2opt_fast(tour, arr, lo, hi, limit, D, C, z_ends, cspeeds):
    n = tour.shape[0]
    t = arr[lo]
    prev = tour[lo]
    for k in range(hi, lo, -1):
        t += igp_edge_tt(prev, tour[k], t, D, C, z_ends, cspeeds)
        if t >= limit:
            return t
        prev = tour[k]
    nxt = tour[hi + 1] if hi + 1 < n else tour[0]
    t += igp_edge_tt(prev, nxt, t, D, C, z_ends, cspeeds)
    return t


@njit(nogil=True, cache=False)
def igp_eval_oropt_fast(tour, arr, i, L, q, D, C, z_ends, cspeeds):
    n = tour.shape[0]
    if q > i + L - 1:
        cmp_idx = q + 1
        limit = arr[cmp_idx] - 1e-7
        t = arr[i - 1]
        prev = tour[i - 1]
        for k in range(i + L, q + 1):
            t += igp_edge_tt(prev, tour[k], t, D, C, z_ends, cspeeds)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        for k in range(i, i + L):
            t += igp_edge_tt(prev, tour[k], t, D, C, z_ends, cspeeds)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        nxt = tour[q + 1] if q + 1 < n else tour[0]
        t += igp_edge_tt(prev, nxt, t, D, C, z_ends, cspeeds)
        return t, cmp_idx
    else:
        cmp_idx = i + L
        limit = arr[cmp_idx] - 1e-7
        t = arr[q]
        prev = tour[q]
        for k in range(i, i + L):
            t += igp_edge_tt(prev, tour[k], t, D, C, z_ends, cspeeds)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        for k in range(q + 1, i):
            t += igp_edge_tt(prev, tour[k], t, D, C, z_ends, cspeeds)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        nxt = tour[i + L] if i + L < n else tour[0]
        t += igp_edge_tt(prev, nxt, t, D, C, z_ends, cspeeds)
        return t, cmp_idx


@njit(nogil=True, cache=False)
def igp_local_double_bridge(tour, max_span=80):
    n = tour.shape[0]
    if n <= 12:
        out = tour.copy()
        if n >= 4:
            for _ in range(2):
                i_sw = np.random.randint(1, n)
                j_sw = np.random.randint(1, n)
                if i_sw != j_sw:
                    tmp = out[i_sw]
                    out[i_sw] = out[j_sw]
                    out[j_sw] = tmp
        return out, 0, n
    span = min(n - 2, max_span)
    base = np.random.randint(1, n - span)
    w = max(2, span // 4)
    a = base + np.random.randint(0, w)
    b = a + 1 + np.random.randint(0, w)
    c = b + 1 + np.random.randint(0, w)
    d = min(n - 1, c + 1 + np.random.randint(0, w))
    out = np.empty(n, dtype=np.int64)
    idx = 0
    for k in range(0, a):
        out[idx] = tour[k]; idx += 1
    for k in range(c, d):
        out[idx] = tour[k]; idx += 1
    for k in range(b, c):
        out[idx] = tour[k]; idx += 1
    for k in range(a, b):
        out[idx] = tour[k]; idx += 1
    for k in range(d, n):
        out[idx] = tour[k]; idx += 1
    return out, a - 1, d + 1


@njit(nogil=True, cache=False)
def igp_td_ls_dlb(tour, arr, pos, dlb, buf, D, C, z_ends, cspeeds, cand_list, deadline):
    n = tour.shape[0]
    KL = min(K_LS, cand_list.shape[1])
    ev = 0
    improved = True
    while improved:
        improved = False
        for i in range(n):
            u_node = tour[i]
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
                if (ev & 127) == 0 and now() >= deadline:
                    return ev, True
                limit = arr[hi + 1] - 1e-7
                t_new = igp_eval_2opt_fast(tour, arr, lo, hi, limit, D, C, z_ends, cspeeds)
                if t_new < limit:
                    _reverse(tour, lo + 1, hi)
                    for k in range(lo + 1, hi + 1):
                        pos[tour[k]] = k
                        dlb[tour[k]] = 0
                    for k in range(max(0, lo - 2), min(n, lo + 4)):
                        dlb[tour[k]] = 0
                    for k in range(max(0, hi - 3), min(n, hi + 3)):
                        dlb[tour[k]] = 0
                    igp_compute_arr_from(tour, arr, lo, D, C, z_ends, cspeeds)
                    improved = True
                    found_i = True
                    break
            if not found_i and i >= 1:
                for L in range(1, 4):
                    if found_i or i + L - 1 > n - 1:
                        break
                    u_first = tour[i]
                    u_last = tour[i + L - 1]
                    for jj in range(KL):
                        for variant in range(2):
                            q = pos[cand_list[u_first, jj]] if variant == 0 else pos[cand_list[u_last, jj]] - 1
                            if q < 0 or (q >= i - 1 and q <= i + L - 1):
                                continue
                            ev += 1
                            if (ev & 127) == 0 and now() >= deadline:
                                return ev, True
                            t_new, cmp_idx = igp_eval_oropt_fast(tour, arr, i, L, q, D, C, z_ends, cspeeds)
                            if t_new < arr[cmp_idx] - 1e-7:
                                lo = apply_oropt(tour, pos, buf, i, L, q)
                                for k in range(max(0, lo - 1), min(n, cmp_idx + 1)):
                                    dlb[tour[k]] = 0
                                start = lo - 1 if lo >= 1 else 0
                                igp_compute_arr_from(tour, arr, start, D, C, z_ends, cspeeds)
                                improved = True
                                found_i = True
                                break
                        if found_i:
                            break
            if not found_i:
                dlb[u_node] = 1
    return ev, False


@njit(nogil=True, cache=False)
def igp_run_ils_td_plus(D, C, z_ends, cspeeds, cand_list, time_limit, seed):
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    arr = np.zeros(n + 1, dtype=np.float64)
    best_arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    dlb = np.zeros(n, dtype=np.uint8)
    buf = np.empty(4, dtype=np.int64)
    best = igp_td_nn_tour(D, C, z_ends, cspeeds)
    for k in range(n):
        pos[best[k]] = k
    igp_compute_arr_from(best, arr, 0, D, C, z_ends, cspeeds)
    ev, _ = igp_td_ls_dlb(best, arr, pos, dlb, buf, D, C, z_ends, cspeeds, cand_list, deadline)
    best_len = arr[n]
    best_arr[:] = arr[:]
    kicks = 0
    while now() < deadline:
        cand, s_idx, e_idx = igp_local_double_bridge(best, 80)
        kicks += 1
        for k in range(n):
            pos[cand[k]] = k
        arr[:s_idx + 1] = best_arr[:s_idx + 1]
        dlb[:] = 1
        for k in range(max(0, s_idx - 2), min(n, e_idx + 4)):
            dlb[cand[k]] = 0
        igp_compute_arr_from(cand, arr, s_idx, D, C, z_ends, cspeeds)
        e2, _ = igp_td_ls_dlb(cand, arr, pos, dlb, buf, D, C, z_ends, cspeeds, cand_list, deadline)
        ev += e2
        if arr[n] < best_len - 1e-9:
            best_len = arr[n]
            best = cand.copy()
            best_arr[:] = arr[:]
    best_len = igp_tour_cost(best, D, C, z_ends, cspeeds)
    return best_len, ev, kicks, best


@njit(nogil=True, cache=False)
def igp_run_rdp_md(D, C, z_ends, cspeeds, cand_list, time_limit, seed, beam_width=256):
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    KL = min(15, cand_list.shape[1])
    best_tour = igp_td_nn_tour(D, C, z_ends, cspeeds)
    best_cost = igp_tour_cost(best_tour, D, C, z_ends, cspeeds)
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
    while passes < 4 and now() < deadline:
        passes += 1
        noise_amp = 0.0 if passes == 1 else (0.015 if (passes & 1) == 0 else 0.035)
        cur_tours[0, 0] = 0
        cur_masks[0] = np.uint64(1)
        cur_times[0] = 0.0
        cur_cnt = 1
        aborted = False
        for step in range(1, n):
            if (step & 7) == 0 and now() >= deadline:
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
                    if (cur_masks[b] & bit) == 0:
                        t_arr = t_cur + igp_edge_tt(u, v, t_cur, D, C, z_ends, cspeeds)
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
                        bit = np.uint64(1) << np.uint64(v)
                        if (cur_masks[b] & bit) == 0:
                            t_arr = t_cur + igp_edge_tt(u, v, t_cur, D, C, z_ends, cspeeds)
                            sc = t_arr * (1.0 + noise_amp * np.random.rand())
                            h = (np.uint64(v + 1) * np.uint64(0x9E3779B97F4A7C15)) ^ ((cur_masks[b] | bit) * np.uint64(0xBF58476D1CE4E5B9))
                            cand_parent[n_cand] = b
                            cand_node[n_cand] = v
                            cand_time[n_cand] = t_arr
                            cand_score[n_cand] = sc
                            cand_hash[n_cand] = h
                            n_cand += 1
                            added += 1
                            if added >= 4:
                                break
            actual = 0
            for ci in range(n_cand):
                sc = cand_score[ci]
                if actual == H and sc >= sel_sc[actual - 1]:
                    continue
                hh = cand_hash[ci]
                dup = False
                for s_i in range(actual):
                    if seen_hashes[s_i] == hh:
                        if sc < sel_sc[s_i]:
                            sel_idx[s_i] = ci
                            sel_sc[s_i] = sc
                            while s_i > 0 and sel_sc[s_i] < sel_sc[s_i - 1]:
                                sel_sc[s_i], sel_sc[s_i - 1] = sel_sc[s_i - 1], sel_sc[s_i]
                                sel_idx[s_i], sel_idx[s_i - 1] = sel_idx[s_i - 1], sel_idx[s_i]
                                seen_hashes[s_i], seen_hashes[s_i - 1] = seen_hashes[s_i - 1], seen_hashes[s_i]
                                s_i -= 1
                        dup = True
                        break
                if dup:
                    continue
                pos_ins = actual if actual < H else H - 1
                if actual < H:
                    actual += 1
                while pos_ins > 0 and sc < sel_sc[pos_ins - 1]:
                    sel_sc[pos_ins] = sel_sc[pos_ins - 1]
                    sel_idx[pos_ins] = sel_idx[pos_ins - 1]
                    seen_hashes[pos_ins] = seen_hashes[pos_ins - 1]
                    pos_ins -= 1
                sel_sc[pos_ins] = sc
                sel_idx[pos_ins] = ci
                seen_hashes[pos_ins] = hh
            for a_i in range(actual):
                ci = sel_idx[a_i]
                p_b = cand_parent[ci]
                v = cand_node[ci]
                for k in range(step):
                    nxt_tours[a_i, k] = cur_tours[p_b, k]
                nxt_tours[a_i, step] = v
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
                tot = cur_times[b] + igp_edge_tt(u, 0, cur_times[b], D, C, z_ends, cspeeds)
                if tot < best_cost:
                    best_cost = tot
                    best_tour = cur_tours[b].copy()
    best_cost = igp_tour_cost(best_tour, D, C, z_ends, cspeeds)
    return best_cost, passes, best_tour


# ==============================================================================
# 4. DOSYA YÜKLEYİCİ VE SUITE A (ADAMO 2020) / SUITE B (CORDEAU 2014) KOŞUCULARI
# ==============================================================================
def load_published_json(fpath):
    with open(fpath, "r", encoding="utf-8") as f:
        d = json.load(f)
    n = int(d["end_depot"])  # depo=0 + müşteriler=1..n-1 ; dönüş=end_depot
    raw_D = np.array(d["distances"], dtype=np.float64)
    raw_C = np.array(d["clusters"], dtype=np.int64)
    D = np.ascontiguousarray(raw_D[:n, :n].copy())
    C = np.ascontiguousarray(raw_C[:n, :n].copy())
    for u in range(1, n):
        D[u, 0] = raw_D[u, n]
        C[u, 0] = raw_C[u, n]
    D[0, 0] = 0.0
    C[0, 0] = 0
    z_ends = np.ascontiguousarray(np.array([z[1] for z in d["speed_zones"]], dtype=np.float64))
    cspeeds = np.ascontiguousarray(np.array(d["cluster_speeds"], dtype=np.float64))
    v_max = float(cspeeds.max())
    cand = build_cand_list(D, min(K_CAND, n - 1))
    rad = build_cand_list(D, min(K_RAD, n - 1))
    return D, C, z_ends, cspeeds, v_max, cand, rad, n


def run_suite_adamo2020():
    print("=" * 116)
    print("S7-A: ADAMO, GHIANI & GUERRIERO (2020, COR) YAYIMLANMIŞ SAF TD-TSP KIYASLAMA SETİ (72 Örnek, n=15..40)")
    print("      Referans: Lera-Romero, Miranda-Bront & Soulignac (2022, INFORMS JOC) Kanıtlanmış Kesin Optimumları (OPT_pub)")
    print("=" * 116)
    with open(os.path.join(ADAMO_DIR, "published_optima.json"), "r", encoding="utf-8") as f:
        pub_opt = json.load(f)

    # JIT ısınma ve doğrulama: 15_70_A_A1 kesin optimum kontrolü
    D0, C0, z0, cs0, vm0, cd0, rd0, n0 = load_published_json(os.path.join(ADAMO_DIR, "15_70_A_A1.json"))
    chk_hk = igp_held_karp_exact(D0, C0, z0, cs0)
    assert abs(chk_hk - pub_opt["15_70_A_A1"]) < 0.02, f"HK mismatch: {chk_hk} vs {pub_opt['15_70_A_A1']}"
    igp_run_rdp_md(D0, C0, z0, cs0, cd0, 0.02, 1, 64)
    igp_run_ils_td_plus(D0, C0, z0, cs0, cd0, 0.02, 1)
    igp_solve_rr(D0, C0, z0, cs0, vm0, cd0, rd0, 0.02, 1, 10, 0.04, RUIN_RADIAL, True)
    print(f"  [DOĞRULAMA] 15_70_A_A1: Held-Karp={chk_hk:.4f} vs Yayımlanmış OPT_pub={pub_opt['15_70_A_A1']:.2f} (Fark={abs(chk_hk-pub_opt['15_70_A_A1']):.4f})")

    inst_names = sorted(pub_opt.keys(), key=lambda x: (int(x.split("_")[0]), int(x.split("_")[1]), x.split("_")[2], x.split("_")[3]))
    seeds = [9100000 + 1000 * (r + 1) for r in range(10)]
    per_inst_rows = []

    for nm in inst_names:
        D, C, z_ends, cspeeds, v_max, cand, rad, n = load_published_json(os.path.join(ADAMO_DIR, f"{nm}.json"))
        n_cust = n - 1
        opt_val = float(pub_opt[nm])
        # n=15,20 için tam kesin değeri de doğrula (2-ondalık yuvarlama hatasını sıfırla)
        if n_cust == 15:
            opt_exact = float(igp_held_karp_exact(D, C, z_ends, cspeeds))
            assert abs(opt_exact - opt_val) < 0.02, f"{nm}: {opt_exact} vs {opt_val}"
            opt_ref = opt_exact
        else:
            opt_ref = opt_val
        budget = 0.15 if n_cust <= 20 else (0.25 if n_cust <= 30 else 0.35)
        m_win = min(20, n - 4)

        tasks = []
        for r, s in enumerate(seeds):
            tasks.append((("rdp", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, cd=cand, b=budget: igp_run_rdp_md(D, C, z, cs, cd, b, s, 256))))
            tasks.append((("plus", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, cd=cand, b=budget: igp_run_ils_td_plus(D, C, z, cs, cd, b, s))))
            tasks.append((("stat", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_RADIAL, False))))
            tasks.append((("radtd", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_RADIAL, True))))
            tasks.append((("gertd", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_TENSION, True))))
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [(k, ex.submit(fn)) for k, fn in tasks]
            res = {k: f.result()[0] for k, f in futs}

        # Her koşu için gap (yayımlanmış 2-ondalık yuvarlama toleransı: <= 0.015)
        def _m(key):
            vals = np.array([res[(key, r)] for r in range(10)], dtype=np.float64)
            gaps = np.maximum(0.0, (vals - opt_ref) / opt_ref * 100.0)
            best_g = float(max(0.0, (vals.min() - opt_ref) / opt_ref * 100.0))
            hits = int(np.sum(vals <= opt_ref + 0.015))
            return float(gaps.mean()), best_g, hits, float(vals.mean())

        rdp_g, rdp_bg, rdp_h, rdp_m = _m("rdp")
        pls_g, pls_bg, pls_h, pls_m = _m("plus")
        st_g, st_bg, st_h, st_m = _m("stat")
        rt_g, rt_bg, rt_h, rt_m = _m("radtd")
        gt_g, gt_bg, gt_h, gt_m = _m("gertd")

        per_inst_rows.append({
            "instance": nm, "n_cust": n_cust, "jam": nm.split("_")[1], "pattern": nm.split("_")[2],
            "budget_s": budget, "opt_pub": opt_val, "opt_ref": opt_ref,
            "rdp_gap_pct": rdp_g, "rdp_best_gap_pct": rdp_bg, "rdp_hits10": rdp_h,
            "ilstd_plus_gap_pct": pls_g, "ilstd_plus_best_gap_pct": pls_bg, "ilstd_plus_hits10": pls_h,
            "rad_stat_gap_pct": st_g, "rad_stat_best_gap_pct": st_bg, "rad_stat_hits10": st_h,
            "rad_td_gap_pct": rt_g, "rad_td_best_gap_pct": rt_bg, "rad_td_hits10": rt_h,
            "ger_td_gap_pct": gt_g, "ger_td_best_gap_pct": gt_bg, "ger_td_hits10": gt_h,
            "rdp_mean": rdp_m, "ilstd_plus_mean": pls_m, "rad_stat_mean": st_m, "rad_td_mean": rt_m, "ger_td_mean": gt_m,
        })

    out_csv = os.path.join(SCRIPT_DIR, "results_supp_adamo2020_pub.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_inst_rows[0].keys()))
        w.writeheader()
        w.writerows(per_inst_rows)

    # n bazlı özet yazdır
    print("\n  --- Adamo, Ghiani & Guerriero (2020) Yayımlanmış Kesin Optimuma Göre Özet (Her n'de 12 Örnek x 10 Koşu = 120 Koşu) ---")
    for n_c in [15, 20, 25, 30, 35, 40]:
        sub = [r for r in per_inst_rows if r["n_cust"] == n_c]
        def _agg(col_g, col_bg, col_h):
            mg = float(np.mean([r[col_g] for r in sub]))
            mbg = float(np.mean([r[col_bg] for r in sub]))
            th = int(np.sum([r[col_h] for r in sub]))
            ih = int(np.sum([1 for r in sub if r[col_h] > 0]))
            return mg, mbg, th, ih
        rg, rbg, rh, rih = _agg("rdp_gap_pct", "rdp_best_gap_pct", "rdp_hits10")
        pg, pbg, ph, pih = _agg("ilstd_plus_gap_pct", "ilstd_plus_best_gap_pct", "ilstd_plus_hits10")
        sg, sbg, sh, sih = _agg("rad_stat_gap_pct", "rad_stat_best_gap_pct", "rad_stat_hits10")
        rtg, rtbg, rth, rtih = _agg("rad_td_gap_pct", "rad_td_best_gap_pct", "rad_td_hits10")
        gtg, gtbg, gth, gtih = _agg("ger_td_gap_pct", "ger_td_best_gap_pct", "ger_td_hits10")
        # Eşleşik Wilcoxon: Rad|TD vs Rad|Stat
        d_rs = np.array([(r["rad_td_mean"] - r["rad_stat_mean"]) / r["rad_stat_mean"] * 100.0 for r in sub])
        p_rs = float(stats.wilcoxon(d_rs).pvalue) if np.any(np.abs(d_rs) > 1e-9) else 1.0
        print(f"  [Adamo n={n_c:2d} | {sub[0]['budget_s']:.2f}s] RDP=%{rg:5.2f}({rih:2d}/12) | ILS-TD+=%{pg:5.2f}({pih:2d}/12) | "
              f"Rad|Stat=%{sg:5.2f}({sih:2d}/12) | Rad|TD=%{rtg:5.2f} [Enİyi=%{rtbg:4.2f}] ({rtih:2d}/12, {rth:3d}/120) | "
              f"Ger|TD=%{gtg:5.2f} [Enİyi=%{gtbg:4.2f}] ({gtih:2d}/12, {gth:3d}/120) | Δ(RadTD-Stat)={d_rs.mean():+5.2f}% p={p_rs:.2e}")
    # Genel 72 örnek özeti
    d_all_rs = np.array([(r["rad_td_mean"] - r["rad_stat_mean"]) / r["rad_stat_mean"] * 100.0 for r in per_inst_rows])
    d_all_rdp = np.array([(r["rad_td_mean"] - r["rdp_mean"]) / r["rdp_mean"] * 100.0 for r in per_inst_rows])
    p_all_rs = float(stats.wilcoxon(d_all_rs).pvalue)
    p_all_rdp = float(stats.wilcoxon(d_all_rdp).pvalue)
    print(f"  [GENEL 72 ÖRNEK] RDP=%{np.mean([r['rdp_gap_pct'] for r in per_inst_rows]):.2f} | "
          f"ILS-TD+=%{np.mean([r['ilstd_plus_gap_pct'] for r in per_inst_rows]):.2f} | "
          f"Rad|Stat=%{np.mean([r['rad_stat_gap_pct'] for r in per_inst_rows]):.2f} | "
          f"Rad|TD=%{np.mean([r['rad_td_gap_pct'] for r in per_inst_rows]):.2f} (Enİyi=%{np.mean([r['rad_td_best_gap_pct'] for r in per_inst_rows]):.2f}, "
          f"{sum(1 for r in per_inst_rows if r['rad_td_hits10']>0)}/72 opt) | "
          f"Ger|TD=%{np.mean([r['ger_td_gap_pct'] for r in per_inst_rows]):.2f} (Enİyi=%{np.mean([r['ger_td_best_gap_pct'] for r in per_inst_rows]):.2f}, "
          f"{sum(1 for r in per_inst_rows if r['ger_td_hits10']>0)}/72 opt) | "
          f"Δ(RadTD-Stat)={d_all_rs.mean():+.2f}% (p={p_all_rs:.2e}) | Δ(RadTD-RDP)={d_all_rdp.mean():+.2f}% (p={p_all_rdp:.2e})")


def run_suite_cordeau2014():
    print("\n" + "=" * 116)
    print("S7-B: CORDEAU, GHIANI & GUERRIERO (2014, Transp. Sci.) ORİJİNAL YAYIMLANMIŞ TD-TSP ÖRNEKLERİ (72 Örnek, n=15..40)")
    print("      Referans: n=15,20 için Held-Karp Kesin Optimumu (OPT_HK); n=25..40 için Cordeau vd. (2014) Referans Turu (BKS_CGG)")
    print("=" * 116)
    with open(os.path.join(CGG_DIR, "published_solutions.json"), "r", encoding="utf-8") as f:
        pub_sols = json.load(f)

    inst_names = sorted(pub_sols.keys(), key=lambda x: (int(x.split("_")[0]), int(x.split("_")[1]), x.split("_")[2], x.split("_")[3]))
    seeds = [9200000 + 1000 * (r + 1) for r in range(10)]
    per_inst_rows = []

    for nm in inst_names:
        D, C, z_ends, cspeeds, v_max, cand, rad, n = load_published_json(os.path.join(CGG_DIR, f"{nm}.json"))
        n_cust = n - 1
        # Yayımlanmış Cordeau referans turunun resmi IGP maliyeti
        sol_path = pub_sols[nm]["solution"]
        bks_tour = np.array(sol_path[:-1], dtype=np.int64)  # sondaki end_depot çıkarılır (döngü 0'a döner)
        bks_cost = float(igp_tour_cost(bks_tour, D, C, z_ends, cspeeds))
        if n_cust <= 20:
            opt_exact = float(igp_held_karp_exact(D, C, z_ends, cspeeds))
            ref_cost = opt_exact
            ref_type = "OPT_HK"
        else:
            ref_cost = bks_cost
            ref_type = "BKS_CGG"

        budget = 0.15 if n_cust <= 20 else (0.25 if n_cust <= 30 else 0.35)
        m_win = min(20, n - 4)

        tasks = []
        for r, s in enumerate(seeds):
            tasks.append((("rdp", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, cd=cand, b=budget: igp_run_rdp_md(D, C, z, cs, cd, b, s, 256))))
            tasks.append((("plus", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, cd=cand, b=budget: igp_run_ils_td_plus(D, C, z, cs, cd, b, s))))
            tasks.append((("stat", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_RADIAL, False))))
            tasks.append((("radtd", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_RADIAL, True))))
            tasks.append((("gertd", r), (lambda s=s, D=D, C=C, z=z_ends, cs=cspeeds, vm=v_max, cd=cand, rd=rad, b=budget, mw=m_win: igp_solve_rr(D, C, z, cs, vm, cd, rd, b, s, mw, 0.04, RUIN_TENSION, True))))
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [(k, ex.submit(fn)) for k, fn in tasks]
            res = {k: f.result()[0] for k, f in futs}

        def _m(key):
            vals = np.array([res[(key, r)] for r in range(10)], dtype=np.float64)
            gaps = (vals - ref_cost) / ref_cost * 100.0
            best_g = float((vals.min() - ref_cost) / ref_cost * 100.0)
            hits = int(np.sum(vals <= ref_cost + 1e-4 * max(1.0, ref_cost)))
            return float(gaps.mean()), best_g, hits, float(vals.mean())

        rdp_g, rdp_bg, rdp_h, rdp_m = _m("rdp")
        pls_g, pls_bg, pls_h, pls_m = _m("plus")
        st_g, st_bg, st_h, st_m = _m("stat")
        rt_g, rt_bg, rt_h, rt_m = _m("radtd")
        gt_g, gt_bg, gt_h, gt_m = _m("gertd")

        per_inst_rows.append({
            "instance": nm, "n_cust": n_cust, "d_level": nm.split("_")[1], "pattern": nm.split("_")[2],
            "budget_s": budget, "ref_type": ref_type, "bks_cgg": bks_cost, "ref_cost": ref_cost,
            "rdp_gap_pct": rdp_g, "rdp_best_gap_pct": rdp_bg, "rdp_hits10": rdp_h,
            "ilstd_plus_gap_pct": pls_g, "ilstd_plus_best_gap_pct": pls_bg, "ilstd_plus_hits10": pls_h,
            "rad_stat_gap_pct": st_g, "rad_stat_best_gap_pct": st_bg, "rad_stat_hits10": st_h,
            "rad_td_gap_pct": rt_g, "rad_td_best_gap_pct": rt_bg, "rad_td_hits10": rt_h,
            "ger_td_gap_pct": gt_g, "ger_td_best_gap_pct": gt_bg, "ger_td_hits10": gt_h,
            "rdp_mean": rdp_m, "ilstd_plus_mean": pls_m, "rad_stat_mean": st_m, "rad_td_mean": rt_m, "ger_td_mean": gt_m,
        })

    out_csv = os.path.join(SCRIPT_DIR, "results_supp_cordeau2014_pub.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_inst_rows[0].keys()))
        w.writeheader()
        w.writerows(per_inst_rows)

    print("\n  --- Cordeau, Ghiani & Guerriero (2014) Orijinal Örnekleri Özeti (Her n'de 12 Örnek x 10 Koşu = 120 Koşu) ---")
    for n_c in [15, 20, 25, 30, 35, 40]:
        sub = [r for r in per_inst_rows if r["n_cust"] == n_c]
        def _agg(col_g, col_bg, col_h):
            return (float(np.mean([r[col_g] for r in sub])),
                    float(np.mean([r[col_bg] for r in sub])),
                    int(np.sum([r[col_h] for r in sub])),
                    int(np.sum([1 for r in sub if r[col_h] > 0])))
        rg, rbg, rh, rih = _agg("rdp_gap_pct", "rdp_best_gap_pct", "rdp_hits10")
        pg, pbg, ph, pih = _agg("ilstd_plus_gap_pct", "ilstd_plus_best_gap_pct", "ilstd_plus_hits10")
        sg, sbg, sh, sih = _agg("rad_stat_gap_pct", "rad_stat_best_gap_pct", "rad_stat_hits10")
        rtg, rtbg, rth, rtih = _agg("rad_td_gap_pct", "rad_td_best_gap_pct", "rad_td_hits10")
        gtg, gtbg, gth, gtih = _agg("ger_td_gap_pct", "ger_td_best_gap_pct", "ger_td_hits10")
        d_rs = np.array([(r["rad_td_mean"] - r["rad_stat_mean"]) / r["rad_stat_mean"] * 100.0 for r in sub])
        p_rs = float(stats.wilcoxon(d_rs).pvalue) if np.any(np.abs(d_rs) > 1e-9) else 1.0
        print(f"  [CGG14 n={n_c:2d} ({sub[0]['ref_type']:7s}) | {sub[0]['budget_s']:.2f}s] RDP={rg:+5.2f}%({rih:2d}/12) | "
              f"ILS-TD+={pg:+5.2f}%({pih:2d}/12) | Rad|Stat={sg:+5.2f}%({sih:2d}/12) | "
              f"Rad|TD={rtg:+5.2f}% [Enİyi={rtbg:+5.2f}%] ({rtih:2d}/12, {rth:3d}/120) | "
              f"Ger|TD={gtg:+5.2f}% [Enİyi={gtbg:+5.2f}%] ({gtih:2d}/12, {gth:3d}/120) | Δ(RadTD-Stat)={d_rs.mean():+5.2f}% p={p_rs:.2e}")
    d_all_rs = np.array([(r["rad_td_mean"] - r["rad_stat_mean"]) / r["rad_stat_mean"] * 100.0 for r in per_inst_rows])
    d_all_rdp = np.array([(r["rad_td_mean"] - r["rdp_mean"]) / r["rdp_mean"] * 100.0 for r in per_inst_rows])
    print(f"  [GENEL 72 ÖRNEK] RDP={np.mean([r['rdp_gap_pct'] for r in per_inst_rows]):+.2f}% | "
          f"ILS-TD+={np.mean([r['ilstd_plus_gap_pct'] for r in per_inst_rows]):+.2f}% | "
          f"Rad|Stat={np.mean([r['rad_stat_gap_pct'] for r in per_inst_rows]):+.2f}% | "
          f"Rad|TD={np.mean([r['rad_td_gap_pct'] for r in per_inst_rows]):+.2f}% (Enİyi={np.mean([r['rad_td_best_gap_pct'] for r in per_inst_rows]):+.2f}%, "
          f"{sum(1 for r in per_inst_rows if r['rad_td_hits10']>0)}/72 <=ref) | "
          f"Ger|TD={np.mean([r['ger_td_gap_pct'] for r in per_inst_rows]):+.2f}% (Enİyi={np.mean([r['ger_td_best_gap_pct'] for r in per_inst_rows]):+.2f}%, "
          f"{sum(1 for r in per_inst_rows if r['ger_td_hits10']>0)}/72 <=ref) | "
          f"Δ(RadTD-Stat)={d_all_rs.mean():+.2f}% (p={stats.wilcoxon(d_all_rs).pvalue:.2e}) | "
          f"Δ(RadTD-RDP)={d_all_rdp.mean():+.2f}% (p={stats.wilcoxon(d_all_rdp).pvalue:.2e})")


def update_ref_bounds_with_official_opt_tours():
    print("\n" + "=" * 116)
    print("S6-B GÜNCELLEME: 7 RESMİ TSPLIB .opt.tour DOSYASI İLE STATİK OPTİMUM TURUN TD SÜRESİ (results_supp_ref_bounds.csv)")
    print("=" * 116)
    raw_map = {}
    for fname in ["results_dev_raw.csv", "results_test_raw.csv"]:
        with open(os.path.join(SCRIPT_DIR, fname), "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw_map.setdefault((row["instance"], row["method"]), []).append(float(row["cost"]))

    ref_rows = []
    for name in DEV_INSTANCES + TEST_INSTANCES:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, 1.0)
        _, _, shift0, amp0, Tp0, _, _, _ = prepare_instance(name, 0.0)
        n = D.shape[0]
        opt_st = OPT_STATIC[name]
        mean_pace = 1.0 + 0.5 * float(amp.mean())
        b_avg_pace = mean_pace * opt_st

        opt_tour_path = os.path.join(SCRIPT_DIR, "instances", f"{name}.opt.tour")
        best_stat_tour = None
        is_exact_opt = False
        if os.path.exists(opt_tour_path):
            nodes = []
            in_sec = False
            with open(opt_tour_path, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    s = ln.strip()
                    if s == "TOUR_SECTION":
                        in_sec = True
                        continue
                    if s in ("-1", "EOF"):
                        break
                    if in_sec:
                        for tok in s.split():
                            if tok == "-1":
                                in_sec = False
                                break
                            if tok.isdigit():
                                nodes.append(int(tok) - 1)
            if len(nodes) == n:
                idx0 = nodes.index(0)
                nodes = nodes[idx0:] + nodes[:idx0]
                best_stat_tour = np.array(nodes, dtype=np.int64)
                is_exact_opt = True
        if best_stat_tour is None:
            # lin318 ve rat575 için en iyi statik turu bul (5s x 3 tohum en iyisi)
            best_st_len = 1e30
            for sd in [1001, 1002, 1003]:
                _, _, tr = solve_rr(D, shift0, amp0, Tp0, cand, rad, 5.0, sd, 28, 0.02, RUIN_RADIAL, False)
                sl = float(td_tour_cost(tr, D, shift0, amp0, Tp0))
                if sl < best_st_len:
                    best_st_len = sl
                    best_stat_tour = tr.copy()
            # depo 0'a döndür
            idx0 = int(np.where(best_stat_tour == 0)[0][0])
            best_stat_tour = np.concatenate((best_stat_tour[idx0:], best_stat_tour[:idx0]))

        stat_len = float(td_tour_cost(best_stat_tour, D, shift0, amp0, Tp0))
        rev_tour = best_stat_tour.copy()
        rev_tour[1:] = rev_tour[1:][::-1]
        c_td_fwd = float(td_tour_cost(best_stat_tour, D, shift, amp, Tp))
        c_td_rev = float(td_tour_cost(rev_tour, D, shift, amp, Tp))
        c_td_stat_best = min(c_td_fwd, c_td_rev)

        v_st = np.array(raw_map[(name, "RR[Rad|Stat]")], dtype=np.float64)
        v_rad = np.array(raw_map[(name, "RR[Rad|TD]")], dtype=np.float64)
        v_ger = np.array(raw_map[(name, "RR[Ger|TD]")], dtype=np.float64)
        best_found = float(min(v_rad.min(), v_ger.min()))
        mean_stat = float(v_st.mean())
        mean_rad = float(v_rad.mean())
        mean_ger = float(v_ger.mean())
        save_mean_pct = (mean_ger - c_td_stat_best) / c_td_stat_best * 100.0
        save_best_pct = (best_found - c_td_stat_best) / c_td_stat_best * 100.0

        ref_rows.append({
            "instance": name, "n": n, "opt_static": opt_st, "stat_tour_len": stat_len,
            "is_exact_opt_tour": is_exact_opt,
            "lb_loose": lb, "b_avg_pace": b_avg_pace,
            "c_td_of_stat_tour": c_td_stat_best,
            "rad_stat_mean": mean_stat, "rad_td_mean": mean_rad, "ger_td_mean": mean_ger,
            "best_td_found": best_found,
            "ger_td_lb_gap_pct": (mean_ger / lb - 1.0) * 100.0,
            "ger_td_saving_vs_stat_tour_pct": save_mean_pct,
            "best_td_saving_vs_stat_tour_pct": save_best_pct,
        })
        tag = "OPT.TOUR" if is_exact_opt else f"Yak.Stat(+{(stat_len/opt_st-1)*100:.2f}%)"
        print(f"  {name:8s} ({tag:16s}): OPT={opt_st:8.0f} | LB={lb:9.1f} | E[p]*OPT={b_avg_pace:9.1f} | "
              f"C_TD(pi*_stat)={c_td_stat_best:9.1f} | StatR&R={mean_stat:9.1f} | Rad|TD={mean_rad:9.1f} | "
              f"Ger|TD={mean_ger:9.1f} (Enİyi={best_found:9.1f}) | Kazanç={save_mean_pct:+6.2f}% (Enİyi={save_best_pct:+6.2f}%)")

    out_csv = os.path.join(SCRIPT_DIR, "results_supp_ref_bounds.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ref_rows[0].keys()))
        w.writeheader()
        w.writerows(ref_rows)


def main():
    sys.stdout = Tee(os.path.join(SCRIPT_DIR, "std_bench_output.txt"))
    t0 = time.perf_counter()
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()
    print(f"Standart Benchmark Betiği: {os.path.abspath(__file__)}")
    print(f"SHA-256                  : {sha}")
    run_suite_adamo2020()
    run_suite_cordeau2014()
    update_ref_bounds_with_official_opt_tours()
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0:.1f} sn. TÜM YAYIMLANMIŞ STANDART KIYASLAMALAR TAMAMLANDI.")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
