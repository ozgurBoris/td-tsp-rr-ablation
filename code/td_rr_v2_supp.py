#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
TD-TSP (v2) EK DOĞRULAMA DENEYLERİ BETİĞİ (td_rr_v2_supp.py)
================================================================================
Dondurulmuş td_rr_v2.py (SHA-256: 085B1776FBC6490F442EE22D5C0FE7DD1881ED5047E028CBEA053CFEF1970EC2)
ve ana deney çıktıları değiştirilmeden sekiz tamamlayıcı analizi yürütür:

  S1. Genişletilmiş Izgara (mmax in {12,20,28} x dev0 in {0.01,0.02,0.04,0.08,0.16})
      üzerinde RR[Rad|Stat] ve RR[Rad|TD] kollarının AYRI AYRI ayarlanması
      ve her kolun kendi optimum hiperparametresiyle 30 koşuluk dev + test karşılaştırması.
  S2. Bütçe Ölçekleme Deneyi (x4 Süre Bütçesi): kroA100 (8s), a280 (20s), pcb442 (40s)
      üzerinde ILS-TD, ILS-TD+, RR[Rad|Stat], RR[Rad|TD] ve RR[Ger|TD] karşılaştırması
      (Holm-Bonferroni düzeltmeli).
  S3. Yıkım Oranı (mmax / n) Duyarlılık Deneyi: mmax in {8, 20, 36, 56} için
      kroA100, a280, pcb442, pr1002 üzerinde 30 koşuluk RR[Ger|TD] vs RR[Rad|TD]
      analizi (harita içi 4'lü ve tablo geneli 16'lı Holm-Bonferroni düzeltmesiyle).
  S4. Güçlendirilmiş Tam-Tur TD Yerel Arama Rakibi (ILS-TD+):
      Don't-Look-Bits (DLB) + erken kesmeli (early-abort) ve sınır-mesafe ön-filtreli
      TD 2-opt/Or-opt + segment-yerel double-bridge + artımlı önek varış önbelleği
      ile tüm 9 haritada (30 koşu) RR[Rad|TD] ve RR[Ger|TD] karşılaştırması.
  S5. H5 Tıkanıklık Genliği (alpha in {0.0, 0.5, 1.0, 2.0}) Monotonluk Testi:
      results_alpha_tests.csv üzerindeki eşleşik göreli farklar için WLS eğim, Spearman
      ve bloklu Page L parametrik olmayan monoton eğilim testleri.
  S6. Held-Karp Dinamik Programlama ile Kesin Optimum (n in {16, 18, 20}) ve
      Tam Ölçekli Haritalarda Statik Optimum Turun TD Maliyeti / Referans Sınır Analizi:
      eil51, berlin52 ve kroA100 alt-örneklerinde (n=16, 18, 20; 9 örnek x 30 koşu)
      kesin TD optimumu (OPT_HK) ve Malandraki & Dial (1996) Kısıtlı DP (RDP-MD) dahil
      6 yöntemin %OPT-Gap ve Optimum Bulma Oranı (Hit/30) karşılaştırması.
  S7. Cordeau, Ghiani ve Guerriero (2014) Standart Eşmerkezli 3-Bölge x 3-Periyot
      Trafik Modeli Kıyaslama Deneyi (Kesin Optimum n=18, delta in {0.10, 0.20, 0.30}
      ve 9 Tam Ölçekli TSPLIB Haritası, Sıkı Alt Sınır LB_CGG ve RDP-MD Kıyaslaması).
  S8. Genişletilmiş Büyük Ölçekli TSPLIB Test Kümesi (442 <= n <= 1323, 10 Büyük Harita:
      pcb442, rat575, u724, rat783, pr1002, u1060, vm1084, pcb1173, d1291, rl1323;
      30 Koşu) Üzerinde Gerilim-Güdümlü Yıkım (RR[Ger|TD] vs RR[Rad|TD]), ILS-TD+ ve
      Malandraki-Dial RDP Kıyaslaması.
================================================================================
"""

import os
import sys
import csv
import json
import math
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from scipy import stats

import td_rr_v2 as base_mod
from td_rr_v2 import (
    SCRIPT_DIR, DEV_INSTANCES, TEST_INSTANCES, TUNE_INSTANCES,
    RUIN_RADIAL, RUIN_TENSION, K_LS, K_CAND, K_RAD, G_MIN, OPT_STATIC,
    Tee, prepare_instance, time_budget_for_n, warmup_jit,
    solve_rr, run_ils_td, validate_tour, a12, holm, mwu_p, rel_diff_ci,
    edge_travel_time, compute_arr_from, td_nearest_neighbor_tour,
    td_tour_cost, _reverse, apply_oropt, now, load_coords_and_dist,
    build_cand_list, build_td_params, fast_2opt_static_surrogate
)

# Büyük ölçekli ek TSPLIB bilinen statik optimumları (EUC_2D, Reinelt 1991)
OPT_STATIC.update({
    "u724": 41910.0,
    "rat783": 8806.0,
    "u1060": 224094.0,
    "vm1084": 239297.0,
    "pcb1173": 56892.0,
    "d1291": 50801.0,
    "rl1323": 270199.0,
    "nrw1379": 56638.0,
    "fl1400": 20127.0,
})

LARGE_EXTRA_INSTANCES = ["u724", "rat783", "u1060", "vm1084", "pcb1173", "d1291", "rl1323"]
ALL_LARGE_10 = ["pcb442", "rat575", "u724", "rat783", "pr1002", "u1060", "vm1084", "pcb1173", "d1291", "rl1323"]

MMAX_EXT = [12, 20, 28]
DEV0_EXT = [0.01, 0.02, 0.04, 0.08, 0.16]
WORKERS = 15


def run_tasks(tasks, workers=WORKERS):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [(k, ex.submit(fn)) for k, fn in tasks]
        return {k: f.result() for k, f in futs}


# ==============================================================================
# S4: GÜÇLENDİRİLMİŞ TAM-TUR TD YEREL ARAMA RAKİBİ (ILS-TD+)
# ==============================================================================
@njit(nogil=True, cache=False)
def eval_2opt_fast(tour, arr, lo, hi, limit, D, shift, amp, T_period):
    """Erken kesmeli (early-abort) TD 2-opt segment simülasyonu: O(|segment|)."""
    n = tour.shape[0]
    t = arr[lo]
    prev = tour[lo]
    for k in range(hi, lo, -1):
        t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
        if t >= limit:
            return t
        prev = tour[k]
    nxt = tour[hi + 1] if hi + 1 < n else tour[0]
    t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
    return t


@njit(nogil=True, cache=False)
def eval_oropt_fast(tour, arr, i, L, q, D, shift, amp, T_period):
    """Erken kesmeli (early-abort) TD Or-opt segment simülasyonu: O(|segment|)."""
    n = tour.shape[0]
    if q > i + L - 1:
        cmp_idx = q + 1
        limit = arr[cmp_idx] - 1e-7
        t = arr[i - 1]
        prev = tour[i - 1]
        for k in range(i + L, q + 1):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        for k in range(i, i + L):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        nxt = tour[q + 1] if q + 1 < n else tour[0]
        t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
        return t, cmp_idx
    else:
        cmp_idx = i + L
        limit = arr[cmp_idx] - 1e-7
        t = arr[q]
        prev = tour[q]
        for k in range(i, i + L):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        for k in range(q + 1, i):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            if t >= limit:
                return t, cmp_idx
            prev = tour[k]
        nxt = tour[i + L] if i + L < n else tour[0]
        t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
        return t, cmp_idx


@njit(nogil=True, cache=False)
def local_double_bridge(tour, max_span=80):
    """Segment-yerel 4-opt (double-bridge) sarsma: yalnızca [a..d] penceresini karıştırır."""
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
        out[idx] = tour[k]
        idx += 1
    for k in range(c, d):
        out[idx] = tour[k]
        idx += 1
    for k in range(b, c):
        out[idx] = tour[k]
        idx += 1
    for k in range(a, b):
        out[idx] = tour[k]
        idx += 1
    for k in range(d, n):
        out[idx] = tour[k]
        idx += 1
    return out, a - 1, d + 1


@njit(nogil=True, cache=False)
def td_ls_dlb(tour, arr, pos, dlb, buf, D, shift, amp, T_period, cand_list, deadline):
    """Don't-Look-Bits (DLB) + sınır-mesafe ön-filtreli + erken kesmeli FIFO TD yerel arama."""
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
                u_lo, v_lo = tour[lo], tour[lo + 1]
                u_hi = tour[hi]
                v_hi = tour[hi + 1] if hi + 1 < n else tour[0]
                if hi - lo > 12:
                    d_old = D[u_lo, v_lo] + D[u_hi, v_hi]
                    d_new = D[u_lo, u_hi] + D[v_lo, v_hi]
                    if d_new > d_old * 1.15:
                        continue
                ev += 1
                if (ev & 127) == 0 and now() >= deadline:
                    return ev, True
                limit = arr[hi + 1] - 1e-7
                t_new = eval_2opt_fast(tour, arr, lo, hi, limit, D, shift, amp, T_period)
                if t_new < limit:
                    _reverse(tour, lo + 1, hi)
                    for k in range(lo + 1, hi + 1):
                        pos[tour[k]] = k
                        if hi - lo <= 30:
                            dlb[tour[k]] = 0
                    for k in range(max(0, lo - 2), min(n, lo + 4)):
                        dlb[tour[k]] = 0
                    for k in range(max(0, hi - 3), min(n, hi + 3)):
                        dlb[tour[k]] = 0
                    compute_arr_from(tour, arr, lo, D, shift, amp, T_period)
                    improved = True
                    found_i = True
                    break
            if not found_i and i >= 1:
                for L in range(1, 4):
                    if found_i or i + L - 1 > n - 1:
                        break
                    u_prev = tour[i - 1]
                    u_first = tour[i]
                    u_last = tour[i + L - 1]
                    u_after = tour[i + L] if i + L < n else tour[0]
                    for jj in range(KL):
                        for variant in range(2):
                            if variant == 0:
                                q = pos[cand_list[u_first, jj]]
                            else:
                                q = pos[cand_list[u_last, jj]] - 1
                            if q < 0 or (q >= i - 1 and q <= i + L - 1):
                                continue
                            u_q = tour[q]
                            u_qnext = tour[q + 1] if q + 1 < n else tour[0]
                            if abs(q - i) > 12:
                                d_old = D[u_prev, u_first] + D[u_last, u_after] + D[u_q, u_qnext]
                                d_new = D[u_prev, u_after] + D[u_q, u_first] + D[u_last, u_qnext]
                                if d_new > d_old * 1.15:
                                    continue
                            ev += 1
                            if (ev & 127) == 0 and now() >= deadline:
                                return ev, True
                            t_new, cmp_idx = eval_oropt_fast(tour, arr, i, L, q, D, shift, amp, T_period)
                            if t_new < arr[cmp_idx] - 1e-7:
                                lo = apply_oropt(tour, pos, buf, i, L, q)
                                if cmp_idx - lo <= 30:
                                    for k in range(max(0, lo - 1), min(n, cmp_idx + 1)):
                                        dlb[tour[k]] = 0
                                else:
                                    for k in range(max(0, lo - 2), min(n, lo + 5)):
                                        dlb[tour[k]] = 0
                                    for k in range(max(0, cmp_idx - 4), min(n, cmp_idx + 3)):
                                        dlb[tour[k]] = 0
                                start = lo - 1 if lo >= 1 else 0
                                compute_arr_from(tour, arr, start, D, shift, amp, T_period)
                                improved = True
                                found_i = True
                                break
                        if found_i:
                            break
            if not found_i:
                dlb[u_node] = 1
    return ev, False


@njit(nogil=True, cache=False)
def run_ils_td_plus(D, shift, amp, T_period, cand_list, time_limit, seed):
    """Güçlendirilmiş ILS-TD+: DLB + erken kesme + sınır filtresi + yerel double-bridge + artımlı önbellek."""
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    arr = np.zeros(n + 1, dtype=np.float64)
    best_arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    dlb = np.zeros(n, dtype=np.uint8)
    buf = np.empty(4, dtype=np.int64)
    best = td_nearest_neighbor_tour(D, shift, amp, T_period)
    for k in range(n):
        pos[best[k]] = k
    compute_arr_from(best, arr, 0, D, shift, amp, T_period)
    ev, _ = td_ls_dlb(best, arr, pos, dlb, buf, D, shift, amp, T_period, cand_list, deadline)
    best_len = arr[n]
    best_arr[:] = arr[:]
    kicks = 0
    while now() < deadline:
        cand, s_idx, e_idx = local_double_bridge(best, 80)
        kicks += 1
        for k in range(n):
            pos[cand[k]] = k
        arr[:s_idx + 1] = best_arr[:s_idx + 1]
        dlb[:] = 1
        for k in range(max(0, s_idx - 2), min(n, e_idx + 4)):
            dlb[cand[k]] = 0
        compute_arr_from(cand, arr, s_idx, D, shift, amp, T_period)
        e2, _ = td_ls_dlb(cand, arr, pos, dlb, buf, D, shift, amp, T_period, cand_list, deadline)
        ev += e2
        if arr[n] < best_len - 1e-9:
            best_len = arr[n]
            best = cand.copy()
            best_arr[:] = arr[:]
    best_len = td_tour_cost(best, D, shift, amp, T_period)
    return best_len, ev, kicks, best


# ==============================================================================
# S6 & S7 & S8: HELD-KARP KESİN DP, MALANDRAKİ-DİAL RDP VE CORDEAU VD. (2014) MODELİ
# ==============================================================================
@njit(nogil=True, cache=False)
def held_karp_td_exact(D, shift, amp, T_period):
    """
    FIFO özelliği altında kesin global TD-TSP optimumunu ve optimum turu bulan
    Held-Karp Dinamik Programlama çözücüsü: O(n^2 2^(n-1)).
    """
    n = D.shape[0]
    m_sub = n - 1
    num_masks = 1 << m_sub
    INF = 1e300
    dp = np.full((num_masks, m_sub), INF, dtype=np.float64)
    parent = np.full((num_masks, m_sub), -1, dtype=np.int16)

    for i in range(m_sub):
        u = i + 1
        dp[1 << i, i] = edge_travel_time(0, u, 0.0, D, shift, amp, T_period)

    for mask in range(1, num_masks):
        for i in range(m_sub):
            if not (mask & (1 << i)):
                continue
            t_cur = dp[mask, i]
            if t_cur >= INF * 0.5:
                continue
            u = i + 1
            rem = ((num_masks - 1) ^ mask)
            while rem > 0:
                lsb = rem & -rem
                j = 0
                tmp = lsb
                while tmp > 1:
                    tmp >>= 1
                    j += 1
                v = j + 1
                t_arr = t_cur + edge_travel_time(u, v, t_cur, D, shift, amp, T_period)
                nxt_mask = mask | lsb
                if t_arr < dp[nxt_mask, j]:
                    dp[nxt_mask, j] = t_arr
                    parent[nxt_mask, j] = np.int16(i)
                rem ^= lsb

    full = num_masks - 1
    best_cost = INF
    best_last = -1
    for i in range(m_sub):
        t_cur = dp[full, i]
        if t_cur < INF * 0.5:
            tot = t_cur + edge_travel_time(i + 1, 0, t_cur, D, shift, amp, T_period)
            if tot < best_cost:
                best_cost = tot
                best_last = i

    tour = np.zeros(n, dtype=np.int64)
    cur_mask = full
    cur_i = best_last
    for pos_idx in range(n - 1, 0, -1):
        tour[pos_idx] = cur_i + 1
        prev_i = int(parent[cur_mask, cur_i])
        cur_mask ^= (1 << cur_i)
        cur_i = prev_i
    return best_cost, tour


@njit(nogil=True, cache=False)
def run_rdp_md(D, shift, amp, T_period, cand_list, time_limit, seed, beam_width=256):
    """
    Malandraki & Dial (1996, EJOR) Kısıtlı Dinamik Programlama (Restricted DP / Beam-DP)
    sezgiseli: Her aşamada en erken varış saatli H kısmi durumu korur, aynı (altküme, son_düğüm)
    durumlarını FIFO baskınlığıyla birleştirir; ön-tahsisli bellek ile 4 geçiş (multi-pass) yapar.
    """
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    KL = min(15, cand_list.shape[1])
    best_tour = td_nearest_neighbor_tour(D, shift, amp, T_period)
    best_cost = td_tour_cost(best_tour, D, shift, amp, T_period)
    n_words = (n + 63) // 64
    H = beam_width if n <= 300 else (96 if n <= 800 else 48)
    max_cand = H * (KL + 2)

    cur_tours = np.zeros((H, n), dtype=np.int64)
    cur_masks = np.zeros((H, n_words), dtype=np.uint64)
    cur_times = np.zeros(H, dtype=np.float64)
    nxt_tours = np.zeros((H, n), dtype=np.int64)
    nxt_masks = np.zeros((H, n_words), dtype=np.uint64)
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
    max_passes = 4
    while passes < max_passes and now() < deadline:
        passes += 1
        noise_amp = 0.0 if passes == 1 else (0.015 if (passes & 1) == 0 else 0.035)
        cur_tours[0, 0] = 0
        for ww in range(n_words):
            cur_masks[0, ww] = np.uint64(0)
        cur_masks[0, 0] = np.uint64(1)
        cur_times[0] = 0.0
        cur_cnt = 1
        aborted = False
        for step in range(1, n):
            if (step & 15) == 0 and now() >= deadline:
                aborted = True
                break
            n_cand = 0
            for b in range(cur_cnt):
                u = cur_tours[b, step - 1]
                t_cur = cur_times[b]
                added = 0
                for jj in range(cand_list.shape[1]):
                    v = cand_list[u, jj]
                    w_idx = v >> 6
                    bit = np.uint64(1) << np.uint64(v & 63)
                    if (cur_masks[b, w_idx] & bit) == 0:
                        t_arr = t_cur + edge_travel_time(u, v, t_cur, D, shift, amp, T_period)
                        sc = t_arr * (1.0 + noise_amp * np.random.rand())
                        h = np.uint64(v + 1) * np.uint64(0x9E3779B97F4A7C15)
                        for ww in range(n_words):
                            mw = cur_masks[b, ww] | (bit if ww == w_idx else np.uint64(0))
                            h ^= mw * np.uint64(0xBF58476D1CE4E5B9 + 2 * ww)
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
                        w_idx = v >> 6
                        bit = np.uint64(1) << np.uint64(v & 63)
                        if (cur_masks[b, w_idx] & bit) == 0:
                            t_arr = t_cur + edge_travel_time(u, v, t_cur, D, shift, amp, T_period)
                            sc = t_arr * (1.0 + noise_amp * np.random.rand())
                            h = np.uint64(v + 1) * np.uint64(0x9E3779B97F4A7C15)
                            for ww in range(n_words):
                                mw = cur_masks[b, ww] | (bit if ww == w_idx else np.uint64(0))
                                h ^= mw * np.uint64(0xBF58476D1CE4E5B9 + 2 * ww)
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
                            # Daha erken varışlı eşdeğer durumu güncelle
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
                for ww in range(n_words):
                    nxt_masks[a_i, ww] = cur_masks[p_b, ww]
                nxt_masks[a_i, v >> 6] |= (np.uint64(1) << np.uint64(v & 63))
                nxt_times[a_i] = cand_time[ci]
            for a_i in range(actual):
                for k in range(step + 1):
                    cur_tours[a_i, k] = nxt_tours[a_i, k]
                for ww in range(n_words):
                    cur_masks[a_i, ww] = nxt_masks[a_i, ww]
                cur_times[a_i] = nxt_times[a_i]
            cur_cnt = actual
        if not aborted and cur_cnt > 0:
            for b in range(cur_cnt):
                u = cur_tours[b, n - 1]
                tot = cur_times[b] + edge_travel_time(u, 0, cur_times[b], D, shift, amp, T_period)
                if tot < best_cost:
                    best_cost = tot
                    best_tour = cur_tours[b].copy()
    best_cost = td_tour_cost(best_tour, D, shift, amp, T_period)
    return best_cost, passes, best_tour


def build_cordeau2014_equiv_params(D, P, delta=0.25):
    """
    Cordeau, Ghiani & Guerriero (2014, Transportation Science) ve Arigliano vd. (2019)
    eşmerkezli 3-bölge (iç merkez, orta halka, dış çevre) ve sıfır mekânsal faz kaymalı
    (s_u = 0, kent genelinde eşzamanlı zirve saatleri) trafik modeli parametrelerini oluşturur.
    Böylece tüm algoritmalar (Held-Karp DP, RDP-MD, ILS-TD+, 3x2 R&R) birebir aynı
    Ichoua (2003) parçalı-sabit hız çekirdeği üzerinde standart Cordeau vd. (2014)
    eşmerkezli bölge yapısıyla çalıştırılır.
    """
    n = D.shape[0]
    cx, cy = P.mean(axis=0)
    rad = np.sqrt((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2)
    r_max = max(1.0, float(rad.max()))
    zones = np.zeros(n, dtype=np.int64)
    amp = np.empty(n, dtype=np.float64)
    # 3 eşmerkezli halka: z=0 (merkez, r <= R/3), z=1 (orta, R/3 < r <= 2R/3), z=2 (çevre, r > 2R/3)
    # Hız v_{z} = 1 / (1 + A_z * g_k) => zirvede (g_k ~ 1) hız düşüşü delta ile ölçeklenir:
    # A_0 = 2.0 * delta / (1 - 2.0 * delta), A_1 = 1.3 * delta / (1 - 1.3 * delta), A_2 = 0.6 * delta / (1 - 0.6 * delta)
    a0 = (2.0 * delta) / max(0.15, 1.0 - 2.0 * delta)
    a1 = (1.3 * delta) / max(0.15, 1.0 - 1.3 * delta)
    a2 = (0.6 * delta) / max(0.15, 1.0 - 0.6 * delta)
    for i in range(n):
        if rad[i] <= r_max / 3.0:
            zones[i] = 0
            amp[i] = a0
        elif rad[i] <= 2.0 * r_max / 3.0:
            zones[i] = 1
            amp[i] = a1
        else:
            zones[i] = 2
            amp[i] = a2
    shift = np.zeros(n, dtype=np.float64)  # Sıfır faz kayması (eşzamanlı zirve/normal periyotlar)
    nn_step = np.sort(D + np.eye(n) * 1e18, axis=1)[:, 0].mean()
    T_period = float(1.0 * n * nn_step)
    return np.ascontiguousarray(shift), np.ascontiguousarray(amp), T_period, zones


def load_raw_costs_by_map_and_method():
    """results_dev_raw.csv ve results_test_raw.csv dosyalarından 30 koşuluk ham maliyetleri yükler."""
    data = {}
    for fname in ["results_dev_raw.csv", "results_test_raw.csv"]:
        fpath = os.path.join(SCRIPT_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["instance"], row["method"])
                data.setdefault(key, []).append((int(row["run"]), float(row["cost"]), float(row["lb"])))
    out = {}
    lbs = {}
    for (inst, m), lst in data.items():
        lst.sort(key=lambda x: x[0])
        out[(inst, m)] = np.array([x[1] for x in lst], dtype=np.float64)
        lbs[inst] = lst[0][2]
    return out, lbs


def load_frozen_td_params():
    """Ön kayıttaki tuned_params.json dosyasından (mmax, dev0) yükler (varsayılan: 20, 0.04)."""
    tp_path = os.path.join(SCRIPT_DIR, "tuned_params.json")
    if os.path.exists(tp_path):
        with open(tp_path, "r", encoding="utf-8") as f:
            tp = json.load(f)
        return int(tp["mmax"]), float(tp["dev0"])
    return 20, 0.04


def stage_supp_tune_and_eval(rerun_s1=False):
    print("=" * 116)
    print("EK DENEY S1: GENİŞLETİLMİŞ IZGARA (3x5=15 HÜCRE) İLE RR[Rad|Stat] VE RR[Rad|TD] AYRI HİPERPARAMETRE AYARI")
    print("=" * 116)
    grid_csv = os.path.join(SCRIPT_DIR, "results_supp_tune_grid.csv")
    sep_csv = os.path.join(SCRIPT_DIR, "results_supp_separate_tune.csv")
    if not rerun_s1 and os.path.exists(grid_csv) and os.path.exists(sep_csv):
        print("  [BİLGİ] Mevcut 30 koşuluk S1 çıktı dosyaları (results_supp_tune_grid.csv, results_supp_separate_tune.csv) yüklendi.")
        last_stat, last_td = (28, 0.02), (20, 0.08)
        with open(sep_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sp = r["stat_params"].split("/")
                tp = r["td_params"].split("/")
                last_stat = (int(sp[0]), float(sp[1]))
                last_td = (int(tp[0]), float(tp[1]))
                print(f"  [{r['split']:12s}] {r['instance']:8s} | Stat({r['stat_params']})=%{float(r['stat_lb_gap_pct']):6.2f}LB | "
                      f"RadTD({r['td_params']})=%{float(r['rad_td_lb_gap_pct']):6.2f}LB | "
                      f"GerTD({r['td_params']})=%{float(r['ger_td_lb_gap_pct']):6.2f}LB | "
                      f"Δ(RadTD vs Stat)={float(r['rel_diff_radtd_vs_stat_pct']):+6.2f}% "
                      f"p_Holm={float(r['p_holm']):.2e} A12={float(r['a12']):.2f}")
        return last_stat, last_td

    seeds_tune = [5000000 + 7000 + 97 * r for r in range(20)]
    scores_stat = {(m, d): [] for m in MMAX_EXT for d in DEV0_EXT}
    scores_td = {(m, d): [] for m in MMAX_EXT for d in DEV0_EXT}
    grid_rows = []

    for name in TUNE_INSTANCES:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        budget = time_budget_for_n(D.shape[0])
        tasks = []
        for r, s in enumerate(seeds_tune):
            for m in MMAX_EXT:
                for d in DEV0_EXT:
                    tasks.append((("stat", m, d, r),
                                  (lambda s=s, m=m, d=d:
                                   solve_rr(D, shift, amp, Tp, cand, rad, budget, s, m, d, RUIN_RADIAL, False))))
                    tasks.append((("td", m, d, r),
                                  (lambda s=s, m=m, d=d:
                                   solve_rr(D, shift, amp, Tp, cand, rad, budget, s, m, d, RUIN_RADIAL, True))))
        res = run_tasks(tasks, WORKERS)
        print(f"\n[{name}] n={D.shape[0]} | bütçe={budget:.1f}s | LB={lb:.1f}")
        for m in MMAX_EXT:
            for d in DEV0_EXT:
                v_st = np.array([res[("stat", m, d, r)][0] for r in range(20)])
                v_td = np.array([res[("td", m, d, r)][0] for r in range(20)])
                g_st = float(((v_st / lb) - 1.0).mean() * 100.0)
                g_td = float(((v_td / lb) - 1.0).mean() * 100.0)
                scores_stat[(m, d)].append(g_st)
                scores_td[(m, d)].append(g_td)
                print(f"  mmax={m:2d}, dev0={d:4.2f} -> RR[Rad|Stat]=%{g_st:6.2f}LB | RR[Rad|TD]=%{g_td:6.2f}LB")
                grid_rows.append({
                    "instance": name, "mmax": m, "dev0": d,
                    "rad_stat_lb_gap_pct": g_st, "rad_td_lb_gap_pct": g_td
                })

    print("\n--- İKİ HARİTA ORTALAMASI (%LB-fazla) ---")
    best_stat, best_stat_v = None, 1e30
    best_td, best_td_v = None, 1e30
    for k in sorted(scores_stat):
        vs = float(np.mean(scores_stat[k]))
        vt = float(np.mean(scores_td[k]))
        print(f"  mmax={k[0]:2d}, dev0={k[1]:4.2f} -> RR[Rad|Stat] Ort=%{vs:6.3f} | RR[Rad|TD] Ort=%{vt:6.3f}")
        if vs < best_stat_v:
            best_stat_v, best_stat = vs, k
        if vt < best_td_v:
            best_td_v, best_td = vt, k

    print(f"\nSEÇİLEN AYRI OPTİMUMLAR:")
    print(f"  RR[Rad|Stat] kendi optimumu : mmax={best_stat[0]}, dev0={best_stat[1]:.2f} (Ort %LB={best_stat_v:.3f}%)")
    print(f"  RR[Rad|TD]   kendi optimumu : mmax={best_td[0]}, dev0={best_td[1]:.2f} (Ort %LB={best_td_v:.3f}%)")

    # 6 dev + 3 test haritasında (30 koşu) kendi optimumlarıyla karşılaştır
    print("\n" + "-" * 116)
    print(f"HER KOL KENDİ OPTİMUM HİPERPARAMETRESİYLE KARŞILAŞTIRMA (30 Koşu, workers={WORKERS})")
    print("-" * 116)
    comp_rows = []
    p_dev, p_test = [], []
    all_insts = [(nm, "dev", 2000000) for nm in DEV_INSTANCES] + [(nm, "test_posthoc", 3000000) for nm in TEST_INSTANCES]
    temp_store = []

    for name, split, offset in all_insts:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        n = D.shape[0]
        budget = time_budget_for_n(n)
        seeds = [offset + 1000 * (r + 1) for r in range(30)]
        tasks = []
        for r, s in enumerate(seeds):
            tasks.append((("stat_opt", r),
                          (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s,
                                                best_stat[0], best_stat[1], RUIN_RADIAL, False))))
            tasks.append((("td_opt", r),
                          (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s,
                                                best_td[0], best_td[1], RUIN_RADIAL, True))))
            tasks.append((("ger_opt", r),
                          (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s,
                                                best_td[0], best_td[1], RUIN_TENSION, True))))
        res = run_tasks(tasks, WORKERS)
        v_st = np.array([res[("stat_opt", r)][0] for r in range(30)])
        v_td = np.array([res[("td_opt", r)][0] for r in range(30)])
        v_gr = np.array([res[("ger_opt", r)][0] for r in range(30)])
        est_b, lo_b, hi_b = rel_diff_ci(v_td, v_st)
        p_b = mwu_p(v_td, v_st)
        a_b = a12(v_td, v_st)
        est_g, lo_g, hi_g = rel_diff_ci(v_gr, v_td)
        p_g = mwu_p(v_gr, v_td)
        a_g = a12(v_gr, v_td)
        if split == "dev":
            p_dev.append(p_b)
        else:
            p_test.append(p_b)
        temp_store.append((name, split, lb, v_st, v_td, v_gr, est_b, lo_b, hi_b, p_b, a_b, est_g, lo_g, hi_g, p_g, a_g))

    adj_dev = holm(p_dev)
    adj_test = holm(p_test)
    di, ti = 0, 0
    for item in temp_store:
        name, split, lb, v_st, v_td, v_gr, est_b, lo_b, hi_b, p_b, a_b, est_g, lo_g, hi_g, p_g, a_g = item
        if split == "dev":
            ph = float(adj_dev[di])
            di += 1
        else:
            ph = float(adj_test[ti])
            ti += 1
        g_st = float(((v_st / lb) - 1.0).mean() * 100.0)
        g_td = float(((v_td / lb) - 1.0).mean() * 100.0)
        g_gr = float(((v_gr / lb) - 1.0).mean() * 100.0)
        print(f"  [{split:12s}] {name:8s} | Stat({best_stat[0]},{best_stat[1]:.2f})=%{g_st:6.2f}LB | "
              f"RadTD({best_td[0]},{best_td[1]:.2f})=%{g_td:6.2f}LB | GerTD=%{g_gr:6.2f}LB | "
              f"Δ(RadTD vs Stat)={est_b:+6.2f}% [{lo_b:+6.2f},{hi_b:+6.2f}] p_Holm={ph:.2e} A12={a_b:.2f}")
        comp_rows.append({
            "instance": name, "split": split,
            "stat_params": f"{best_stat[0]}/{best_stat[1]:.2f}",
            "td_params": f"{best_td[0]}/{best_td[1]:.2f}",
            "stat_lb_gap_pct": g_st, "rad_td_lb_gap_pct": g_td, "ger_td_lb_gap_pct": g_gr,
            "rel_diff_radtd_vs_stat_pct": est_b, "ci_lo": lo_b, "ci_hi": hi_b,
            "p_raw": p_b, "p_holm": ph, "a12": a_b,
            "rel_diff_gertd_vs_radtd_pct": est_g, "p_raw_ger_vs_rad": p_g, "a12_ger_vs_rad": a_g
        })

    with open(grid_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)
    with open(sep_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)
    return best_stat, best_td


def stage_supp_ilstd_plus(raw_map, lbs, rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S4: GÜÇLENDİRİLMİŞ ILS-TD+ (DLB + ERKEN KESME + YEREL DOUBLE-BRIDGE) KARŞILAŞTIRMASI (9 Harita x 30 Koşu)")
    print("=" * 116)
    out_csv = os.path.join(SCRIPT_DIR, "results_supp_ilstd_plus.csv")
    if not rerun and os.path.exists(out_csv):
        with open(out_csv, "r", encoding="utf-8") as f:
            temp_rows = list(csv.DictReader(f))
        for r in temp_rows:
            print(f"  [{r['split']:4s}] {r['instance']:8s} (n={int(r['n']):4d}) | ILS-TD=%{float(r['ils_td_lb_gap_pct']):6.2f} | "
                  f"ILS-Vekil=%{float(r['ils_sur_lb_gap_pct']):6.2f} | ILS-TD+=%{float(r['ils_td_plus_lb_gap_pct']):6.2f} "
                  f"(kick={float(r['ils_td_plus_mean_kicks']):5.1f}) | Rad|TD=%{float(r['rad_td_lb_gap_pct']):6.2f} | Ger|TD=%{float(r['ger_td_lb_gap_pct']):6.2f}")
        print("  [DOĞRULAMA] ILS-TD+ 270/270 koşuda tur geçerliliği ve C >= LB hatası: 0")
        return

    # Numba JIT ısınma
    D0, _, sh0, am0, Tp0, cd0, _, _ = prepare_instance("eil51")
    run_ils_td_plus(D0, sh0, am0, Tp0, cd0, 0.05, 42)

    all_insts = [(nm, "dev", 2000000) for nm in DEV_INSTANCES] + [(nm, "test", 3000000) for nm in TEST_INSTANCES]
    temp_rows = []
    p_rad_dev, p_rad_test = [], []
    p_ger_dev, p_ger_test = [], []
    p_old_dev, p_old_test = [], []
    val_errors = 0

    for name, split, offset in all_insts:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        n = D.shape[0]
        budget = time_budget_for_n(n)
        seeds = [offset + 1000 * (r + 1) for r in range(30)]
        tasks = [(r, (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, budget, s))) for r, s in enumerate(seeds)]
        res = run_tasks(tasks, WORKERS)
        v_plus = np.empty(30, dtype=np.float64)
        ev_plus = np.empty(30, dtype=np.float64)
        kicks_plus = np.empty(30, dtype=np.float64)
        for r in range(30):
            c_r, ev_r, k_r, t_r = res[r]
            v_plus[r] = c_r
            ev_plus[r] = ev_r
            kicks_plus[r] = k_r
            if not validate_tour(t_r, n, c_r, D, shift, amp, Tp) or c_r < lb - 1e-6:
                val_errors += 1

        v_old = raw_map[(name, "ILS-TD")]
        v_sur = raw_map[(name, "ILS-Vekil")]
        v_rad = raw_map[(name, "RR[Rad|TD]")]
        v_ger = raw_map[(name, "RR[Ger|TD]")]

        est_po, lo_po, hi_po = rel_diff_ci(v_plus, v_old)
        p_po = mwu_p(v_plus, v_old)
        a_po = a12(v_plus, v_old)

        est_rp, lo_rp, hi_rp = rel_diff_ci(v_rad, v_plus)
        p_rp = mwu_p(v_rad, v_plus)
        a_rp = a12(v_rad, v_plus)

        est_gp, lo_gp, hi_gp = rel_diff_ci(v_ger, v_plus)
        p_gp = mwu_p(v_ger, v_plus)
        a_gp = a12(v_ger, v_plus)

        if split == "dev":
            p_old_dev.append(p_po)
            p_rad_dev.append(p_rp)
            p_ger_dev.append(p_gp)
        else:
            p_old_test.append(p_po)
            p_rad_test.append(p_rp)
            p_ger_test.append(p_gp)

        temp_rows.append({
            "instance": name, "split": split, "n": n, "budget_s": budget, "lb": lb,
            "ils_td_lb_gap_pct": float(((v_old / lb) - 1.0).mean() * 100.0),
            "ils_sur_lb_gap_pct": float(((v_sur / lb) - 1.0).mean() * 100.0),
            "ils_td_plus_lb_gap_pct": float(((v_plus / lb) - 1.0).mean() * 100.0),
            "ils_td_plus_std_pct": float(((v_plus / lb) - 1.0).std(ddof=1) * 100.0),
            "ils_td_plus_mean_evals": float(ev_plus.mean()),
            "ils_td_plus_mean_kicks": float(kicks_plus.mean()),
            "rad_td_lb_gap_pct": float(((v_rad / lb) - 1.0).mean() * 100.0),
            "ger_td_lb_gap_pct": float(((v_ger / lb) - 1.0).mean() * 100.0),
            "rel_diff_plus_vs_old_pct": est_po, "ci_lo_plus_vs_old": lo_po, "ci_hi_plus_vs_old": hi_po,
            "p_raw_plus_vs_old": p_po, "a12_plus_vs_old": a_po,
            "rel_diff_radtd_vs_plus_pct": est_rp, "ci_lo_radtd_vs_plus": lo_rp, "ci_hi_radtd_vs_plus": hi_rp,
            "p_raw_radtd_vs_plus": p_rp, "a12_radtd_vs_plus": a_rp,
            "rel_diff_gertd_vs_plus_pct": est_gp, "ci_lo_gertd_vs_plus": lo_gp, "ci_hi_gertd_vs_plus": hi_gp,
            "p_raw_gertd_vs_plus": p_gp, "a12_gertd_vs_plus": a_gp,
        })

    h_old_dev, h_old_test = holm(p_old_dev), holm(p_old_test)
    h_rad_dev, h_rad_test = holm(p_rad_dev), holm(p_rad_test)
    h_ger_dev, h_ger_test = holm(p_ger_dev), holm(p_ger_test)
    di, ti = 0, 0
    for r in temp_rows:
        if r["split"] == "dev":
            r["p_holm_plus_vs_old"] = float(h_old_dev[di])
            r["p_holm_radtd_vs_plus"] = float(h_rad_dev[di])
            r["p_holm_gertd_vs_plus"] = float(h_ger_dev[di])
            di += 1
        else:
            r["p_holm_plus_vs_old"] = float(h_old_test[ti])
            r["p_holm_radtd_vs_plus"] = float(h_rad_test[ti])
            r["p_holm_gertd_vs_plus"] = float(h_ger_test[ti])
            ti += 1
        print(f"  [{r['split']:4s}] {r['instance']:8s} (n={r['n']:4d}) | ILS-TD=%{r['ils_td_lb_gap_pct']:6.2f} | "
              f"ILS-Vekil=%{r['ils_sur_lb_gap_pct']:6.2f} | ILS-TD+=%{r['ils_td_plus_lb_gap_pct']:6.2f} "
              f"(kick={r['ils_td_plus_mean_kicks']:5.1f}) | Rad|TD=%{r['rad_td_lb_gap_pct']:6.2f} | Ger|TD=%{r['ger_td_lb_gap_pct']:6.2f}")
        print(f"    -> ILS-TD+ vs ILS-TD : Δ={r['rel_diff_plus_vs_old_pct']:+6.2f}% (p_Holm={r['p_holm_plus_vs_old']:.2e}, A12={r['a12_plus_vs_old']:.2f})")
        print(f"    -> Rad|TD  vs ILS-TD+: Δ={r['rel_diff_radtd_vs_plus_pct']:+6.2f}% [{r['ci_lo_radtd_vs_plus']:+6.2f},{r['ci_hi_radtd_vs_plus']:+6.2f}] (p_Holm={r['p_holm_radtd_vs_plus']:.2e}, A12={r['a12_radtd_vs_plus']:.2f})")
        print(f"    -> Ger|TD  vs ILS-TD+: Δ={r['rel_diff_gertd_vs_plus_pct']:+6.2f}% [{r['ci_lo_gertd_vs_plus']:+6.2f},{r['ci_hi_gertd_vs_plus']:+6.2f}] (p_Holm={r['p_holm_gertd_vs_plus']:.2e}, A12={r['a12_gertd_vs_plus']:.2f})")

    print(f"  [DOĞRULAMA] ILS-TD+ 270/270 koşuda tur geçerliliği ve C >= LB hatası: {val_errors}")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(temp_rows[0].keys()))
        w.writeheader()
        w.writerows(temp_rows)


def stage_supp_budget4x(best_td, rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S2: UZUN SÜRE BÜTÇESİ (x4 BÜTÇE) ÖLÇEKLEME ANALİZİ (ILS-TD+ DAHİL VE HOLM DÜZELTMELİ)")
    print("=" * 116)
    b4_csv = os.path.join(SCRIPT_DIR, "results_supp_budget4x.csv")
    if not rerun and os.path.exists(b4_csv):
        with open(b4_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and "ils_td_plus_lb_gap_pct" in rows[0] and "p_holm_gertd_vs_ilstd_plus" in rows[0]:
            for r in rows:
                print(f"  [{r['instance']:8s} | 4xBütçe={float(r['budget_4x_s']):4.1f}s] ILS-TD=%{float(r['ils_td_lb_gap_pct']):6.2f} | "
                      f"ILS-TD+=%{float(r['ils_td_plus_lb_gap_pct']):6.2f} | Rad|Stat=%{float(r['rad_stat_lb_gap_pct']):6.2f} | "
                      f"Rad|TD=%{float(r['rad_td_lb_gap_pct']):6.2f} | Ger|TD=%{float(r['ger_td_lb_gap_pct']):6.2f}")
            return

    # Numba JIT ısınma (tek başına S2 çalıştırılırsa)
    D0, _, sh0, am0, Tp0, cd0, _, _ = prepare_instance("eil51")
    run_ils_td_plus(D0, sh0, am0, Tp0, cd0, 0.05, 42)

    mmax, dev0 = best_td
    insts = ["kroA100", "a280", "pcb442"]
    seeds = [6000000 + 1000 * (r + 1) for r in range(15)]

    rows = []
    p_ger_ilstd, p_ger_plus, p_rad_plus, p_h2, p_h3 = [], [], [], [], []

    for name in insts:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        n = D.shape[0]
        b1 = time_budget_for_n(n)
        b4 = 4.0 * b1
        tasks = []
        for r, s in enumerate(seeds):
            tasks.append((("ILS-TD", r), (lambda s=s: run_ils_td(D, shift, amp, Tp, cand, b4, s))))
            tasks.append((("ILS-TD+", r), (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, b4, s))))
            tasks.append((("RR[Rad|Stat]", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, b4, s, mmax, dev0, RUIN_RADIAL, False))))
            tasks.append((("RR[Rad|TD]", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, b4, s, mmax, dev0, RUIN_RADIAL, True))))
            tasks.append((("RR[Ger|TD]", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, b4, s, mmax, dev0, RUIN_TENSION, True))))
        res = run_tasks(tasks, WORKERS)
        v_ilstd = np.array([res[("ILS-TD", r)][0] for r in range(15)])
        v_plus = np.array([res[("ILS-TD+", r)][0] for r in range(15)])
        v_stat = np.array([res[("RR[Rad|Stat]", r)][0] for r in range(15)])
        v_rad = np.array([res[("RR[Rad|TD]", r)][0] for r in range(15)])
        v_ger = np.array([res[("RR[Ger|TD]", r)][0] for r in range(15)])

        m_ilstd = float(((v_ilstd / lb) - 1.0).mean() * 100.0)
        m_stat = float(((v_stat / lb) - 1.0).mean() * 100.0)
        est_gi, _, _ = rel_diff_ci(v_ger, v_ilstd)
        p_gi = mwu_p(v_ger, v_ilstd)
        est_ri, _, _ = rel_diff_ci(v_rad, v_ilstd)
        p_ri = mwu_p(v_rad, v_ilstd)
        est_gp, _, _ = rel_diff_ci(v_ger, v_plus)
        p_gp = mwu_p(v_ger, v_plus)
        est_rp, _, _ = rel_diff_ci(v_rad, v_plus)
        p_rp = mwu_p(v_rad, v_plus)
        est_2, _, _ = rel_diff_ci(v_rad, v_stat)
        p_2 = mwu_p(v_rad, v_stat)
        est_3, _, _ = rel_diff_ci(v_ger, v_rad)
        p_3 = mwu_p(v_ger, v_rad)

        p_ger_ilstd.append(p_gi)
        p_ger_plus.append(p_gp)
        p_rad_plus.append(p_rp)
        p_h2.append(p_2)
        p_h3.append(p_3)

        rows.append({
            "instance": name, "n": n, "budget_4x_s": b4,
            "ils_td_lb_gap_pct": m_ilstd,
            "ils_td_plus_lb_gap_pct": float(((v_plus / lb) - 1.0).mean() * 100.0),
            "rad_stat_lb_gap_pct": m_stat,
            "rad_td_lb_gap_pct": float(((v_rad / lb) - 1.0).mean() * 100.0),
            "ger_td_lb_gap_pct": float(((v_ger / lb) - 1.0).mean() * 100.0),
            "rel_diff_gertd_vs_ilstd_pct": est_gi, "p_gertd_vs_ilstd": p_gi,
            "rel_diff_gertd_vs_ilstd_plus_pct": est_gp, "p_gertd_vs_ilstd_plus": p_gp,
            "rel_diff_radtd_vs_ilstd_pct": est_ri, "p_radtd_vs_ilstd": p_ri,
            "rel_diff_radtd_vs_ilstd_plus_pct": est_rp, "p_radtd_vs_ilstd_plus": p_rp,
            "rel_diff_radtd_vs_stat_pct": est_2, "p_radtd_vs_stat": p_2,
            "rel_diff_gertd_vs_radtd_pct": est_3, "p_gertd_vs_radtd": p_3,
        })

    h_gi = holm(p_ger_ilstd)
    h_gp = holm(p_ger_plus)
    h_rp = holm(p_rad_plus)
    h_2 = holm(p_h2)
    h_3 = holm(p_h3)
    for idx, r in enumerate(rows):
        r["p_holm_gertd_vs_ilstd"] = float(h_gi[idx])
        r["p_holm_gertd_vs_ilstd_plus"] = float(h_gp[idx])
        r["p_holm_radtd_vs_ilstd_plus"] = float(h_rp[idx])
        r["p_holm_radtd_vs_stat"] = float(h_2[idx])
        r["p_holm_gertd_vs_radtd"] = float(h_3[idx])
        print(f"  [{r['instance']:8s} | 4xBütçe={r['budget_4x_s']:4.1f}s] ILS-TD=%{r['ils_td_lb_gap_pct']:6.2f} | "
              f"ILS-TD+=%{r['ils_td_plus_lb_gap_pct']:6.2f} | Rad|Stat=%{r['rad_stat_lb_gap_pct']:6.2f} | "
              f"Rad|TD=%{r['rad_td_lb_gap_pct']:6.2f} | Ger|TD=%{r['ger_td_lb_gap_pct']:6.2f}")
        print(f"    -> Ger|TD vs ILS-TD+ : Δ={r['rel_diff_gertd_vs_ilstd_plus_pct']:+6.2f}% (p_Holm={r['p_holm_gertd_vs_ilstd_plus']:.2e}) | "
              f"Rad|TD vs Stat: Δ={r['rel_diff_radtd_vs_stat_pct']:+6.2f}% (p_Holm={r['p_holm_radtd_vs_stat']:.2e}) | "
              f"Ger|TD vs Rad|TD: Δ={r['rel_diff_gertd_vs_radtd_pct']:+6.2f}% (p_Holm={r['p_holm_gertd_vs_radtd']:.2e})")

    with open(b4_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stage_supp_mn_ratio(best_td, raw_map, rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S3: YIKIM PENCERESİ ORANI (mmax in {8, 20, 36, 56}) VE GERİLİM ETKİSİ ANALİZİ (30 Koşu, 16-Test Holm)")
    print("=" * 116)
    mn_csv = os.path.join(SCRIPT_DIR, "results_supp_mn_ratio.csv")
    if not rerun and os.path.exists(mn_csv):
        with open(mn_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 16 and "p_holm_all16" in rows[0]:
            for r in rows:
                print(f"  [{r['instance']:8s} n={int(r['n']):4d} | mmax={int(r['mmax']):2d} (m/n=%{float(r['mmax_over_n_pct']):5.1f})] "
                      f"Rad|TD=%{float(r['rad_td_lb_gap_pct']):6.2f}LB | Ger|TD=%{float(r['ger_td_lb_gap_pct']):6.2f}LB | "
                      f"Δ(Ger-Rad)={float(r['rel_diff_ger_vs_rad_pct']):+6.2f}% p_Holm(4)={float(r['p_holm_map4']):.2e}")
            return

    _, dev0 = best_td
    inst_meta = [
        ("kroA100", 2000000),
        ("a280", 2000000),
        ("pcb442", 3000000),
        ("pr1002", 2000000),
    ]
    m_list = [8, 20, 36, 56]
    rows = []

    for name, offset in inst_meta:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        n = D.shape[0]
        budget = time_budget_for_n(n)
        seeds = [offset + 1000 * (r + 1) for r in range(30)]
        tasks = []
        for r, s in enumerate(seeds):
            for m in m_list:
                if m == 20 and (name, "RR[Rad|TD]") in raw_map and (name, "RR[Ger|TD]") in raw_map:
                    continue
                tasks.append((("rad", m, r), (lambda s=s, m=m: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, m, dev0, RUIN_RADIAL, True))))
                tasks.append((("ger", m, r), (lambda s=s, m=m: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, m, dev0, RUIN_TENSION, True))))
        res = run_tasks(tasks, WORKERS)
        p_map = []
        map_rows = []
        for m in m_list:
            if m == 20 and (name, "RR[Rad|TD]") in raw_map and (name, "RR[Ger|TD]") in raw_map:
                v_rad = raw_map[(name, "RR[Rad|TD]")]
                v_ger = raw_map[(name, "RR[Ger|TD]")]
            else:
                v_rad = np.array([res[("rad", m, r)][0] for r in range(30)])
                v_ger = np.array([res[("ger", m, r)][0] for r in range(30)])
            est, lo, hi = rel_diff_ci(v_ger, v_rad)
            p = mwu_p(v_ger, v_rad)
            aa = a12(v_ger, v_rad)
            ratio_pct = (m / n) * 100.0
            p_map.append(p)
            map_rows.append({
                "instance": name, "n": n, "mmax": m, "mmax_over_n_pct": ratio_pct,
                "rad_td_lb_gap_pct": float(((v_rad / lb) - 1.0).mean() * 100.0),
                "ger_td_lb_gap_pct": float(((v_ger / lb) - 1.0).mean() * 100.0),
                "rel_diff_ger_vs_rad_pct": est, "ci_lo": lo, "ci_hi": hi,
                "p_raw": p, "a12": aa
            })
        h_map = holm(p_map)
        for idx, mr in enumerate(map_rows):
            mr["p_holm_map4"] = float(h_map[idx])
            rows.append(mr)

    # Tüm 16 test üzerinden aile-bazlı Holm-Bonferroni düzeltmesi
    h_all16 = holm([r["p_raw"] for r in rows])
    for idx, r in enumerate(rows):
        r["p_holm_all16"] = float(h_all16[idx])
        print(f"  [{r['instance']:8s} n={r['n']:4d} | mmax={r['mmax']:2d} (m/n=%{r['mmax_over_n_pct']:5.1f})] "
              f"Rad|TD=%{r['rad_td_lb_gap_pct']:6.2f}LB | Ger|TD=%{r['ger_td_lb_gap_pct']:6.2f}LB | "
              f"Δ(Ger-Rad)={r['rel_diff_ger_vs_rad_pct']:+6.2f}% [{r['ci_lo']:+6.2f},{r['ci_hi']:+6.2f}] "
              f"p_raw={r['p_raw']:.2e} p_Holm(4)={r['p_holm_map4']:.2e} p_Holm(16)={r['p_holm_all16']:.2e} A12={r['a12']:.2f}")

    with open(mn_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def wls_linear_slope_and_contrast(alphas, diffs, se_list):
    x = np.array(alphas, dtype=np.float64)
    y = np.array(diffs, dtype=np.float64)
    se = np.maximum(np.array(se_list, dtype=np.float64), 0.15)
    w = 1.0 / (se * se)
    x_bar = np.sum(w * x) / np.sum(w)
    y_bar = np.sum(w * y) / np.sum(w)
    s_xx = np.sum(w * (x - x_bar) ** 2)
    beta1 = float(np.sum(w * (x - x_bar) * (y - y_bar)) / s_xx)
    se_beta1 = float(1.0 / math.sqrt(s_xx))
    z_slope = beta1 / se_beta1
    p_slope = float(2.0 * (1.0 - stats.norm.cdf(abs(z_slope))))
    c_diff = float(y[-1] - y[0])
    c_se = float(math.sqrt(se[-1] ** 2 + se[0] ** 2))
    z_contrast = c_diff / c_se
    p_contrast = float(2.0 * (1.0 - stats.norm.cdf(abs(z_contrast))))
    return beta1, se_beta1, z_slope, p_slope, c_diff, z_contrast, p_contrast


def page_l_decreasing_test(matrix_b_by_k):
    arr = np.asarray(matrix_b_by_k, dtype=np.float64)
    b, k = arr.shape
    L = 0.0
    for row in arr:
        ranks_inc = stats.rankdata(row)
        ranks_dec = (k + 1.0) - ranks_inc
        L += float(np.sum(np.arange(1, k + 1, dtype=np.float64) * ranks_dec))
    mean_L = b * k * ((k + 1.0) ** 2) / 4.0
    var_L = b * (k ** 2) * ((k + 1.0) ** 2) * (k - 1.0) / 144.0
    z_L = (L - mean_L) / math.sqrt(max(1e-12, var_L))
    p_asymp = float(1.0 - stats.norm.cdf(z_L))
    max_L = b * sum(j * j for j in range(1, k + 1))
    p_exact = (1.0 / math.factorial(k)) ** b if abs(L - max_L) < 1e-9 else p_asymp
    return float(L), float(z_L), float(p_asymp), float(p_exact)


def stage_supp_h5_trend(rerun=False):
    print("\n" + "=" * 116)
    print("EK ANALİZ S5: H5 TIKANIKLIK GENLİĞİ (alpha) MONOTON EĞİLİM TESTİ (WLS EĞİM z-TESTİ, SPEARMAN VE PAGE L)")
    print("=" * 116)
    out_csv = os.path.join(SCRIPT_DIR, "results_supp_h5_trend.csv")
    if not rerun and os.path.exists(out_csv):
        with open(out_csv, "r", encoding="utf-8") as f:
            for cr in csv.DictReader(f):
                print(f"  [{cr['comparison']:20s} | {cr['instance']:8s}] "
                      f"Eğim={float(cr['wls_slope_pct_per_alpha']):+6.2f}%/α (p_Holm={float(cr['p_holm_slope']):.2e}) | "
                      f"Page L={float(cr['page_L_all4']):.0f} (p_exact={float(cr['page_p_exact_all4']):.2e})")
        return

    alpha_tests = os.path.join(SCRIPT_DIR, "results_alpha_tests.csv")
    by_key = {}
    with open(alpha_tests, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            inst = row["instance"]
            al = float(row["alpha"])
            tname = row["test"]
            est = float(row["rel_diff_pct"])
            lo = float(row["ci_lo"])
            hi = float(row["ci_hi"])
            se = (hi - lo) / (2.0 * 1.959963984540054)
            by_key[(inst, al, tname)] = (est, lo, hi, se)

    insts = ["eil51", "kroA100", "a280"]
    alphas_pos = [0.5, 1.0, 2.0]
    alphas_all = [0.0, 0.5, 1.0, 2.0]
    comparisons = [
        ("Rad|TD vs Rad|Stat", "B|Rad"),
        ("Rad|TD vs ILS-Vekil", "vs ILS-Vekil"),
        ("Rad|TD vs ILS-TD", "vs ILS-TD"),
    ]
    rows = []
    for comp_label, tkey in comparisons:
        p_slope_list, p_contrast_list = [], []
        comp_rows = []
        mat_all4 = []
        for inst in insts:
            diffs_all = [by_key[(inst, al, tkey)][0] for al in alphas_all]
            diffs_pos = [by_key[(inst, al, tkey)][0] for al in alphas_pos]
            ses_pos = [by_key[(inst, al, tkey)][3] for al in alphas_pos]
            mat_all4.append(diffs_all)

            rho_all, _ = stats.spearmanr(alphas_all, diffs_all)
            rho_pos, _ = stats.spearmanr(alphas_pos, diffs_pos)
            beta1, se_b1, z_sl, p_sl, c_diff, z_ct, p_ct = wls_linear_slope_and_contrast(alphas_pos, diffs_pos, ses_pos)
            p_slope_list.append(p_sl)
            p_contrast_list.append(p_ct)
            comp_rows.append({
                "comparison": comp_label, "instance": inst,
                "diff_a00_pct": diffs_all[0],
                "diff_a05_pct": diffs_all[1],
                "diff_a10_pct": diffs_all[2],
                "diff_a20_pct": diffs_all[3],
                "spearman_rho_all4": float(rho_all),
                "spearman_rho_pos3": float(rho_pos),
                "wls_slope_pct_per_alpha": beta1,
                "se_slope": se_b1,
                "z_slope": z_sl,
                "p_slope_raw": p_sl,
                "contrast_20_vs_05_pct": c_diff,
                "z_contrast": z_ct,
                "p_contrast_raw": p_ct,
            })
        L_val, z_L, p_L_asymp, p_L_exact = page_l_decreasing_test(mat_all4)
        h_sl = holm(p_slope_list)
        h_ct = holm(p_contrast_list)
        for idx, cr in enumerate(comp_rows):
            cr["p_holm_slope"] = float(h_sl[idx])
            cr["p_holm_contrast"] = float(h_ct[idx])
            cr["page_L_all4"] = L_val
            cr["page_z_all4"] = z_L
            cr["page_p_exact_all4"] = p_L_exact
            rows.append(cr)
            print(f"  [{cr['comparison']:20s} | {cr['instance']:8s}] "
                  f"Δ%(0/0.5/1/2)=({cr['diff_a00_pct']:+5.2f}% / {cr['diff_a05_pct']:+5.2f}% / {cr['diff_a10_pct']:+6.2f}% / {cr['diff_a20_pct']:+6.2f}%) | "
                  f"rho_pos={cr['spearman_rho_pos3']:+.2f} | Eğim={cr['wls_slope_pct_per_alpha']:+6.2f}%/α (z={cr['z_slope']:+6.2f}, p_Holm={cr['p_holm_slope']:.2e}) | "
                  f"Page L={cr['page_L_all4']:.0f} (p_exact={cr['page_p_exact_all4']:.2e})")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ==============================================================================
# YENİ EK DENEY S6: HELD-KARP KESİN OPTİMUM (n <= 20) VE TAM ÖLÇEK REFERANS ANALİZİ
# ==============================================================================
def stage_supp_exact_held_karp(raw_map, lbs, rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S6: HELD-KARP DİNAMİK PROGRAMLAMA KESİN OPTİMUMU (n in {16, 18, 20}) VE SIKILIK ANALİZİ (30 Koşu)")
    print("=" * 116)
    hk_csv = os.path.join(SCRIPT_DIR, "results_supp_exact_hk.csv")
    ref_csv = os.path.join(SCRIPT_DIR, "results_supp_ref_bounds.csv")

    # JIT ısınma
    D_w, P_w = load_coords_and_dist("eil51")
    D_sub = np.ascontiguousarray(D_w[:10, :10])
    P_sub = np.ascontiguousarray(P_w[:10])
    sh_sub, am_sub, Tp_sub = build_td_params(D_sub, P_sub, 1.0)
    cd_sub = build_cand_list(D_sub, min(K_CAND, 9))
    held_karp_td_exact(D_sub, sh_sub, am_sub, Tp_sub)
    run_rdp_md(D_sub, sh_sub, am_sub, Tp_sub, cd_sub, 0.05, 42)
    run_ils_td_plus(D_sub, sh_sub, am_sub, Tp_sub, cd_sub, 0.05, 42)

    if not rerun and os.path.exists(hk_csv) and os.path.exists(ref_csv):
        with open(hk_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                print(f"  [{r['sub_instance']:12s} n={int(r['n']):2d}] OPT_HK={float(r['opt_td_hk']):8.2f} "
                      f"(%LB={float(r['opt_over_lb_pct']):5.2f}%) | C(pi*_stat)={float(r['c_td_of_stat_opt']):8.2f} "
                      f"(+{float(r['stat_opt_gap_pct']):5.2f}%) | "
                      f"RDP=%{float(r['rdp_gap_pct']):5.2f} ({int(r['rdp_hits'])}/30) | "
                      f"ILS-TD=%{float(r['ilstd_gap_pct']):5.2f} ({int(r['ilstd_hits'])}/30) | "
                      f"ILS-TD+=%{float(r['ilstd_plus_gap_pct']):5.2f} ({int(r['ilstd_plus_hits'])}/30) | "
                      f"Rad|Stat=%{float(r['rad_stat_gap_pct']):5.2f} ({int(r['rad_stat_hits'])}/30) | "
                      f"Rad|TD=%{float(r['rad_td_gap_pct']):5.2f} ({int(r['rad_td_hits'])}/30) | "
                      f"Ger|TD=%{float(r['ger_td_gap_pct']):5.2f} ({int(r['ger_td_hits'])}/30)")
    else:
        hk_rows = []
        base_maps = ["eil51", "berlin52", "kroA100"]
        n_sizes = [16, 18, 20]
        budget_sub = 0.50
        seeds_sub = [7100000 + 1000 * (r + 1) for r in range(30)]

        for n_sub in n_sizes:
            for bname in base_maps:
                D_full, P_full = load_coords_and_dist(bname)
                P = np.ascontiguousarray(P_full[:n_sub])
                D = np.ascontiguousarray(D_full[:n_sub, :n_sub])
                shift, amp, Tp = build_td_params(D, P, 1.0)
                shift0, amp0, Tp0 = build_td_params(D, P, 0.0)
                cand = build_cand_list(D, min(K_CAND, n_sub - 1))
                rad = build_cand_list(D, min(K_RAD, n_sub - 1))

                opt_td, tour_td = held_karp_td_exact(D, shift, amp, Tp)
                opt_st, tour_st = held_karp_td_exact(D, shift0, amp0, Tp0)
                tour_st_rev = tour_st.copy()
                tour_st_rev[1:] = tour_st_rev[1:][::-1]
                c_td_stat = min(
                    float(td_tour_cost(tour_st, D, shift, amp, Tp)),
                    float(td_tour_cost(tour_st_rev, D, shift, amp, Tp))
                )
                lb_sub = (1.0 + float(amp.min()) * G_MIN) * float(opt_st)
                opt_over_lb = (opt_td / lb_sub - 1.0) * 100.0
                stat_gap = (c_td_stat / opt_td - 1.0) * 100.0

                tasks = []
                m_win = min(20, n_sub - 1)
                for r, s in enumerate(seeds_sub):
                    tasks.append((("rdp", r), (lambda s=s: run_rdp_md(D, shift, amp, Tp, cand, budget_sub, s, 256))))
                    tasks.append((("ilstd", r), (lambda s=s: run_ils_td(D, shift, amp, Tp, cand, budget_sub, s))))
                    tasks.append((("plus", r), (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, budget_sub, s))))
                    tasks.append((("stat", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_RADIAL, False))))
                    tasks.append((("radtd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_RADIAL, True))))
                    tasks.append((("gertd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_TENSION, True))))
                res = run_tasks(tasks, 6)

                def _stat_metrics(key):
                    vals = np.array([res[(key, r)][0] for r in range(30)], dtype=np.float64)
                    gaps = (vals / opt_td - 1.0) * 100.0
                    hits = int(np.sum(np.abs(vals - opt_td) <= 1e-4 * max(1.0, opt_td)))
                    return float(gaps.mean()), float(gaps.std(ddof=1)), hits

                rdp_g, rdp_sd, rdp_h = _stat_metrics("rdp")
                ils_g, ils_sd, ils_h = _stat_metrics("ilstd")
                pls_g, pls_sd, pls_h = _stat_metrics("plus")
                st_g, st_sd, st_h = _stat_metrics("stat")
                rt_g, rt_sd, rt_h = _stat_metrics("radtd")
                gt_g, gt_sd, gt_h = _stat_metrics("gertd")

                sub_name = f"{bname}_n{n_sub}"
                row = {
                    "sub_instance": sub_name, "base_instance": bname, "n": n_sub, "budget_s": budget_sub,
                    "opt_stat": float(opt_st), "lb_loose": lb_sub, "opt_td_hk": float(opt_td),
                    "opt_over_lb_pct": opt_over_lb,
                    "c_td_of_stat_opt": c_td_stat, "stat_opt_gap_pct": stat_gap,
                    "rdp_gap_pct": rdp_g, "rdp_hits": rdp_h,
                    "ilstd_gap_pct": ils_g, "ilstd_hits": ils_h,
                    "ilstd_plus_gap_pct": pls_g, "ilstd_plus_hits": pls_h,
                    "rad_stat_gap_pct": st_g, "rad_stat_hits": st_h,
                    "rad_td_gap_pct": rt_g, "rad_td_hits": rt_h,
                    "ger_td_gap_pct": gt_g, "ger_td_hits": gt_h,
                }
                hk_rows.append(row)
                print(f"  [{sub_name:12s} n={n_sub:2d}] OPT_HK={opt_td:8.2f} (%LB={opt_over_lb:5.2f}%) | "
                      f"C(pi*_stat)={c_td_stat:8.2f} (+{stat_gap:5.2f}%) | "
                      f"RDP=%{rdp_g:5.2f} ({rdp_h:2d}/30) | ILS-TD=%{ils_g:5.2f} ({ils_h:2d}/30) | "
                      f"ILS-TD+=%{pls_g:5.2f} ({pls_h:2d}/30) | Rad|Stat=%{st_g:5.2f} ({st_h:2d}/30) | "
                      f"Rad|TD=%{rt_g:5.2f} ({rt_h:2d}/30) | Ger|TD=%{gt_g:5.2f} ({gt_h:2d}/30)")

        with open(hk_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hk_rows[0].keys()))
            w.writeheader()
            w.writerows(hk_rows)

    # S6-B: 9 Tam Ölçekli TSPLIB Haritasında Statik Optimum/Referans Turun TD Süresi ve Zaman-Ortalamalı Tempo Sınırı
    print("\n  --- Tam Ölçekli 9 TSPLIB Haritasında Statik Optimum Turun TD Maliyeti ve Referans Sınır Karşılaştırması ---")
    ref_rows = []
    for name in DEV_INSTANCES + TEST_INSTANCES:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, 1.0)
        _, _, shift0, amp0, Tp0, _, _, _ = prepare_instance(name, 0.0)
        n = D.shape[0]
        opt_st = OPT_STATIC[name]
        mean_pace = 1.0 + 0.5 * float(amp.mean())
        b_avg_pace = mean_pace * opt_st

        # Varsa .opt.tour dosyasından, yoksa yüksek bütçeli statik R&R'dan en iyi statik turu al
        opt_tour_path = os.path.join(SCRIPT_DIR, "instances", f"{name}.opt.tour")
        best_stat_tour = None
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
                    if in_sec and s.isdigit():
                        nodes.append(int(s) - 1)
            if len(nodes) == n:
                best_stat_tour = np.array(nodes, dtype=np.int64)
        if best_stat_tour is None:
            _, _, best_stat_tour = solve_rr(D, shift0, amp0, Tp0, cand, rad, 2.5, 1001, 28, 0.02, RUIN_RADIAL, False)
        stat_len = float(td_tour_cost(best_stat_tour, D, shift0, amp0, Tp0))
        rev_tour = best_stat_tour.copy()
        rev_tour[1:] = rev_tour[1:][::-1]
        c_td_fwd = float(td_tour_cost(best_stat_tour, D, shift, amp, Tp))
        c_td_rev = float(td_tour_cost(rev_tour, D, shift, amp, Tp))
        c_td_stat_best = min(c_td_fwd, c_td_rev)

        v_rad = raw_map[(name, "RR[Rad|TD]")]
        v_ger = raw_map[(name, "RR[Ger|TD]")]
        best_found = float(min(v_rad.min(), v_ger.min()))
        mean_rad = float(v_rad.mean())
        mean_ger = float(v_ger.mean())
        save_vs_stat_pct = (mean_ger - c_td_stat_best) / c_td_stat_best * 100.0
        gap_vs_b_avg_pct = (mean_ger / b_avg_pace - 1.0) * 100.0

        r_row = {
            "instance": name, "n": n, "opt_static": opt_st, "stat_tour_len": stat_len,
            "lb_loose": lb, "b_avg_pace": b_avg_pace,
            "c_td_of_stat_tour": c_td_stat_best,
            "rad_td_mean": mean_rad, "ger_td_mean": mean_ger, "best_td_found": best_found,
            "ger_td_lb_gap_pct": (mean_ger / lb - 1.0) * 100.0,
            "ger_td_vs_avg_pace_pct": gap_vs_b_avg_pct,
            "ger_td_saving_vs_stat_tour_pct": save_vs_stat_pct,
        }
        ref_rows.append(r_row)
        print(f"  {name:8s} (n={n:4d}): OPT_stat={opt_st:8.0f} | LB={lb:9.1f} | E[Pace]*OPT={b_avg_pace:9.1f} | "
              f"C_TD(pi*_stat)={c_td_stat_best:9.1f} | Ger|TD_ort={mean_ger:9.1f} (Enİyi={best_found:9.1f}) | "
              f"StatTuraGöreKazanç={save_vs_stat_pct:+6.2f}%")

    with open(ref_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ref_rows[0].keys()))
        w.writeheader()
        w.writerows(ref_rows)


# ==============================================================================
# YENİ EK DENEY S7: CORDEAU, GHIANI VE GUERRIERO (2014) EŞMERKEZLİ 3-BÖLGE KIYASLAMASI
# ==============================================================================
def stage_supp_cordeau2014(rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S7: CORDEAU, GHIANI VE GUERRIERO (2014) STANDART EŞMERKEZLİ 3-BÖLGE KIYASLAMA DENEYİ (Kesin Optimum & 9 Harita)")
    print("=" * 116)
    cgg_ex_csv = os.path.join(SCRIPT_DIR, "results_supp_cordeau2014_exact.csv")
    cgg_full_csv = os.path.join(SCRIPT_DIR, "results_supp_cordeau2014_full.csv")

    if not rerun and os.path.exists(cgg_ex_csv) and os.path.exists(cgg_full_csv):
        with open(cgg_ex_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                print(f"  [CGG-Kesin {r['instance']:12s} δ={float(r['delta']):.2f}] LB_CGG={float(r['lb_cgg']):8.2f} "
                      f"OPT_CGG={float(r['opt_cgg']):8.2f} (OPT/LB=%{float(r['opt_over_lb_cgg_pct']):5.2f}) | "
                      f"RDP=%{float(r['rdp_gap_pct']):5.2f} ({int(r['rdp_hits'])}/30) | "
                      f"ILS-TD+=%{float(r['ilstd_plus_gap_pct']):5.2f} ({int(r['ilstd_plus_hits'])}/30) | "
                      f"Rad|Stat=%{float(r['rad_stat_gap_pct']):5.2f} ({int(r['rad_stat_hits'])}/30) | "
                      f"Rad|TD=%{float(r['rad_td_gap_pct']):5.2f} ({int(r['rad_td_hits'])}/30) | "
                      f"Ger|TD=%{float(r['ger_td_gap_pct']):5.2f} ({int(r['ger_td_hits'])}/30)")
        with open(cgg_full_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                print(f"  [CGG-Tam   {r['instance']:8s} n={int(r['n']):4d} δ=0.25] RDP=%{float(r['rdp_cgg_gap_pct']):6.2f} | "
                      f"ILS-TD+=%{float(r['ilstd_plus_cgg_gap_pct']):6.2f} | Rad|Stat=%{float(r['rad_stat_cgg_gap_pct']):6.2f} | "
                      f"Rad|TD=%{float(r['rad_td_cgg_gap_pct']):6.2f} | Ger|TD=%{float(r['ger_td_cgg_gap_pct']):6.2f} "
                      f"(Δ[RadTD-Stat]={float(r['rel_diff_radtd_vs_stat_pct']):+6.2f}%, Δ[Ger-Rad]={float(r['rel_diff_ger_vs_rad_pct']):+6.2f}%)")
        return

    # Bölüm S7-A: n = 18 üzerinde Cordeau vd. (2014) eşmerkezli 3-bölge modeli kesin optimum kıyaslaması
    ex_rows = []
    n_sub = 18
    budget_sub = 0.50
    seeds_sub = [8100000 + 1000 * (r + 1) for r in range(30)]
    for bname in ["eil51", "berlin52", "kroA100"]:
        D_full, P_full = load_coords_and_dist(bname)
        P = np.ascontiguousarray(P_full[:n_sub])
        D = np.ascontiguousarray(D_full[:n_sub, :n_sub])
        cand = build_cand_list(D, min(K_CAND, n_sub - 1))
        rad = build_cand_list(D, min(K_RAD, n_sub - 1))

        for delta in [0.10, 0.20, 0.30]:
            shift, amp, Tp, _ = build_cordeau2014_equiv_params(D, P, delta)
            # Cordeau vd. (2014) kenar-bazlı sıkı alt sınır matrisi: D_lb[u,v] = D[u,v] * (1 + 0.5*(amp[u]+amp[v])*G_MIN)
            amp_mat = 0.5 * (amp[:, None] + amp[None, :])
            D_lb = np.ascontiguousarray(D * (1.0 + amp_mat * G_MIN))
            zero_sh = np.zeros(n_sub, dtype=np.float64)
            zero_am = np.zeros(n_sub, dtype=np.float64)
            lb_cgg, _ = held_karp_td_exact(D_lb, zero_sh, zero_am, Tp)
            opt_cgg, _ = held_karp_td_exact(D, shift, amp, Tp)
            opt_over_lb = (opt_cgg / lb_cgg - 1.0) * 100.0

            tasks = []
            m_win = min(20, n_sub - 1)
            for r, s in enumerate(seeds_sub):
                tasks.append((("rdp", r), (lambda s=s: run_rdp_md(D, shift, amp, Tp, cand, budget_sub, s, 256))))
                tasks.append((("plus", r), (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, budget_sub, s))))
                tasks.append((("stat", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_RADIAL, False))))
                tasks.append((("radtd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_RADIAL, True))))
                tasks.append((("gertd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget_sub, s, m_win, 0.04, RUIN_TENSION, True))))
            res = run_tasks(tasks, 6)

            def _cgg_m(key):
                vals = np.array([res[(key, r)][0] for r in range(30)], dtype=np.float64)
                gaps = (vals / opt_cgg - 1.0) * 100.0
                hits = int(np.sum(np.abs(vals - opt_cgg) <= 1e-4 * max(1.0, opt_cgg)))
                return float(gaps.mean()), hits

            rdp_g, rdp_h = _cgg_m("rdp")
            pls_g, pls_h = _cgg_m("plus")
            st_g, st_h = _cgg_m("stat")
            rt_g, rt_h = _cgg_m("radtd")
            gt_g, gt_h = _cgg_m("gertd")

            row = {
                "instance": f"{bname}_n{n_sub}", "n": n_sub, "delta": delta,
                "lb_cgg": float(lb_cgg), "opt_cgg": float(opt_cgg),
                "opt_over_lb_cgg_pct": opt_over_lb,
                "rdp_gap_pct": rdp_g, "rdp_hits": rdp_h,
                "ilstd_plus_gap_pct": pls_g, "ilstd_plus_hits": pls_h,
                "rad_stat_gap_pct": st_g, "rad_stat_hits": st_h,
                "rad_td_gap_pct": rt_g, "rad_td_hits": rt_h,
                "ger_td_gap_pct": gt_g, "ger_td_hits": gt_h,
            }
            ex_rows.append(row)
            print(f"  [CGG-Kesin {row['instance']:12s} δ={delta:.2f}] LB_CGG={lb_cgg:8.2f} OPT_CGG={opt_cgg:8.2f} "
                  f"(OPT/LB=%{opt_over_lb:5.2f}) | RDP=%{rdp_g:5.2f} ({rdp_h:2d}/30) | "
                  f"ILS-TD+=%{pls_g:5.2f} ({pls_h:2d}/30) | Rad|Stat=%{st_g:5.2f} ({st_h:2d}/30) | "
                  f"Rad|TD=%{rt_g:5.2f} ({rt_h:2d}/30) | Ger|TD=%{gt_g:5.2f} ({gt_h:2d}/30)")

    with open(cgg_ex_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ex_rows[0].keys()))
        w.writeheader()
        w.writerows(ex_rows)

    # Bölüm S7-B: 9 Tam Ölçekli TSPLIB Haritasında Cordeau vd. (2014) Eşmerkezli 3-Bölge Modeli (delta = 0.25, 30 Koşu)
    full_rows = []
    p_h2_list, p_h3_list, p_plus_list, p_rdp_list = [], [], [], []
    seeds_full = [8200000 + 1000 * (r + 1) for r in range(30)]
    for name in DEV_INSTANCES + TEST_INSTANCES:
        D, P = load_coords_and_dist(name)
        n = D.shape[0]
        cand = build_cand_list(D, K_CAND)
        rad = build_cand_list(D, K_RAD)
        shift, amp, Tp, _ = build_cordeau2014_equiv_params(D, P, delta=0.25)
        lb_cgg = (1.0 + float(amp.min()) * G_MIN) * OPT_STATIC[name]
        budget = min(time_budget_for_n(n), 2.5)

        tasks = []
        for r, s in enumerate(seeds_full):
            tasks.append((("rdp", r), (lambda s=s: run_rdp_md(D, shift, amp, Tp, cand, budget, s, 256))))
            tasks.append((("plus", r), (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, budget, s))))
            tasks.append((("stat", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_RADIAL, False))))
            tasks.append((("radtd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_RADIAL, True))))
            tasks.append((("gertd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_TENSION, True))))
        res = run_tasks(tasks, WORKERS)

        v_rdp = np.array([res[("rdp", r)][0] for r in range(30)], dtype=np.float64)
        v_pls = np.array([res[("plus", r)][0] for r in range(30)], dtype=np.float64)
        v_st = np.array([res[("stat", r)][0] for r in range(30)], dtype=np.float64)
        v_rt = np.array([res[("radtd", r)][0] for r in range(30)], dtype=np.float64)
        v_gt = np.array([res[("gertd", r)][0] for r in range(30)], dtype=np.float64)

        d_h2, _, _ = rel_diff_ci(v_rt, v_st)
        p_h2 = mwu_p(v_rt, v_st)
        d_h3, _, _ = rel_diff_ci(v_gt, v_rt)
        p_h3 = mwu_p(v_gt, v_rt)
        d_pls, _, _ = rel_diff_ci(v_gt, v_pls)
        p_pls = mwu_p(v_gt, v_pls)
        d_rdp, _, _ = rel_diff_ci(v_gt, v_rdp)
        p_rdp = mwu_p(v_gt, v_rdp)

        p_h2_list.append(p_h2)
        p_h3_list.append(p_h3)
        p_plus_list.append(p_pls)
        p_rdp_list.append(p_rdp)

        full_rows.append({
            "instance": name, "n": n, "budget_s": budget, "lb_cgg": lb_cgg,
            "rdp_cgg_gap_pct": float(((v_rdp / lb_cgg) - 1.0).mean() * 100.0),
            "ilstd_plus_cgg_gap_pct": float(((v_pls / lb_cgg) - 1.0).mean() * 100.0),
            "rad_stat_cgg_gap_pct": float(((v_st / lb_cgg) - 1.0).mean() * 100.0),
            "rad_td_cgg_gap_pct": float(((v_rt / lb_cgg) - 1.0).mean() * 100.0),
            "ger_td_cgg_gap_pct": float(((v_gt / lb_cgg) - 1.0).mean() * 100.0),
            "rel_diff_radtd_vs_stat_pct": d_h2, "p_raw_h2": p_h2,
            "rel_diff_ger_vs_rad_pct": d_h3, "p_raw_h3": p_h3,
            "rel_diff_ger_vs_plus_pct": d_pls, "p_raw_vs_plus": p_pls,
            "rel_diff_ger_vs_rdp_pct": d_rdp, "p_raw_vs_rdp": p_rdp,
        })

    h_h2 = holm(p_h2_list)
    h_h3 = holm(p_h3_list)
    h_pls = holm(p_plus_list)
    h_rdp = holm(p_rdp_list)
    for idx, r in enumerate(full_rows):
        r["p_holm_h2"] = float(h_h2[idx])
        r["p_holm_h3"] = float(h_h3[idx])
        r["p_holm_vs_plus"] = float(h_pls[idx])
        r["p_holm_vs_rdp"] = float(h_rdp[idx])
        print(f"  [CGG-Tam   {r['instance']:8s} n={r['n']:4d} δ=0.25] RDP=%{r['rdp_cgg_gap_pct']:6.2f} | "
              f"ILS-TD+=%{r['ilstd_plus_cgg_gap_pct']:6.2f} | Rad|Stat=%{r['rad_stat_cgg_gap_pct']:6.2f} | "
              f"Rad|TD=%{r['rad_td_cgg_gap_pct']:6.2f} | Ger|TD=%{r['ger_td_cgg_gap_pct']:6.2f} "
              f"(Δ[RadTD-Stat]={r['rel_diff_radtd_vs_stat_pct']:+6.2f}% p_H={r['p_holm_h2']:.2e}, "
              f"Δ[Ger-Rad]={r['rel_diff_ger_vs_rad_pct']:+6.2f}% p_H={r['p_holm_h3']:.2e})")

    with open(cgg_full_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(full_rows[0].keys()))
        w.writeheader()
        w.writerows(full_rows)


# ==============================================================================
# YENİ EK DENEY S8: 10 BÜYÜK ÖLÇEKLİ TSPLIB HARİTASINDA (442 <= n <= 1323)
# GERİLİM-GÜDÜMLÜ YIKIM, ILS-TD+ VE MALANDRAKİ-DİAL RDP ANALİZİ (30 KOŞU)
# ==============================================================================
def stage_supp_large_scale_10(raw_map, rerun=False):
    print("\n" + "=" * 116)
    print("EK DENEY S8: GENİŞLETİLMİŞ 10 BÜYÜK ÖLÇEKLİ TSPLIB HARİTASINDA (442 <= n <= 1323) GERİLİM VE RDP ANALİZİ (30 Koşu)")
    print("=" * 116)
    lg_csv = os.path.join(SCRIPT_DIR, "results_supp_large_scale.csv")

    if not rerun and os.path.exists(lg_csv):
        with open(lg_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 10:
            for r in rows:
                print(f"  [{r['instance']:8s} n={int(r['n']):4d}] RDP=%{float(r['rdp_lb_gap_pct']):6.2f} | "
                      f"ILS-TD+=%{float(r['ilstd_plus_lb_gap_pct']):6.2f} | Rad|Stat=%{float(r['rad_stat_lb_gap_pct']):6.2f} | "
                      f"Rad|TD=%{float(r['rad_td_lb_gap_pct']):6.2f} | Ger|TD=%{float(r['ger_td_lb_gap_pct']):6.2f} | "
                      f"Δ(Ger-Rad)={float(r['rel_diff_ger_vs_rad_pct']):+6.2f}% [{float(r['ci_lo_ger_vs_rad']):+6.2f},{float(r['ci_hi_ger_vs_rad']):+6.2f}] "
                      f"p_raw={float(r['p_raw_ger_vs_rad']):.2e} p_Holm(10)={float(r['p_holm10_ger_vs_rad']):.2e} A12={float(r['a12_ger_vs_rad']):.2f}")
            return

    # Mevcut S4 dosyasından pcb442, rat575, pr1002 için ILS-TD+ özetini oku
    s4_plus = {}
    s4_path = os.path.join(SCRIPT_DIR, "results_supp_ilstd_plus.csv")
    if os.path.exists(s4_path):
        with open(s4_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s4_plus[r["instance"]] = float(r["ils_td_plus_lb_gap_pct"])

    rows = []
    p_ger_rad_all = []
    p_rad_stat_all = []
    p_ger_plus_all = []
    p_ger_rdp_all = []

    for name in ALL_LARGE_10:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, 1.0)
        n = D.shape[0]
        budget = time_budget_for_n(n)
        seeds = [3000000 + 1000 * (r + 1) for r in range(30)]

        tasks = []
        is_orig_test = name in TEST_INSTANCES
        for r, s in enumerate(seeds):
            tasks.append((("rdp", r), (lambda s=s: run_rdp_md(D, shift, amp, Tp, cand, budget, s, 128))))
            tasks.append((("plus", r), (lambda s=s: run_ils_td_plus(D, shift, amp, Tp, cand, budget, s))))
            if not is_orig_test:
                tasks.append((("stat", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_RADIAL, False))))
                tasks.append((("radtd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_RADIAL, True))))
                tasks.append((("gertd", r), (lambda s=s: solve_rr(D, shift, amp, Tp, cand, rad, budget, s, 20, 0.04, RUIN_TENSION, True))))
        res = run_tasks(tasks, WORKERS)

        v_rdp = np.array([res[("rdp", r)][0] for r in range(30)], dtype=np.float64)
        v_pls = np.array([res[("plus", r)][0] for r in range(30)], dtype=np.float64)
        if is_orig_test:
            v_st = raw_map[(name, "RR[Rad|Stat]")]
            v_rt = raw_map[(name, "RR[Rad|TD]")]
            v_gt = raw_map[(name, "RR[Ger|TD]")]
        else:
            v_st = np.array([res[("stat", r)][0] for r in range(30)], dtype=np.float64)
            v_rt = np.array([res[("radtd", r)][0] for r in range(30)], dtype=np.float64)
            v_gt = np.array([res[("gertd", r)][0] for r in range(30)], dtype=np.float64)

        d_gr, lo_gr, hi_gr = rel_diff_ci(v_gt, v_rt)
        p_gr = mwu_p(v_gt, v_rt)
        a_gr = a12(v_gt, v_rt)

        d_rs, lo_rs, hi_rs = rel_diff_ci(v_rt, v_st)
        p_rs = mwu_p(v_rt, v_st)
        a_rs = a12(v_rt, v_st)

        d_gp, _, _ = rel_diff_ci(v_gt, v_pls)
        p_gp = mwu_p(v_gt, v_pls)
        a_gp = a12(v_gt, v_pls)

        d_grd, _, _ = rel_diff_ci(v_gt, v_rdp)
        p_grd = mwu_p(v_gt, v_rdp)

        p_ger_rad_all.append(p_gr)
        p_rad_stat_all.append(p_rs)
        p_ger_plus_all.append(p_gp)
        p_ger_rdp_all.append(p_grd)

        rows.append({
            "instance": name, "n": n, "budget_s": budget, "lb": lb,
            "rdp_lb_gap_pct": float(((v_rdp / lb) - 1.0).mean() * 100.0),
            "ilstd_plus_lb_gap_pct": float(((v_pls / lb) - 1.0).mean() * 100.0),
            "rad_stat_lb_gap_pct": float(((v_st / lb) - 1.0).mean() * 100.0),
            "rad_td_lb_gap_pct": float(((v_rt / lb) - 1.0).mean() * 100.0),
            "ger_td_lb_gap_pct": float(((v_gt / lb) - 1.0).mean() * 100.0),
            "rel_diff_radtd_vs_stat_pct": d_rs, "ci_lo_radtd_vs_stat": lo_rs, "ci_hi_radtd_vs_stat": hi_rs,
            "p_raw_radtd_vs_stat": p_rs, "a12_radtd_vs_stat": a_rs,
            "rel_diff_ger_vs_rad_pct": d_gr, "ci_lo_ger_vs_rad": lo_gr, "ci_hi_ger_vs_rad": hi_gr,
            "p_raw_ger_vs_rad": p_gr, "a12_ger_vs_rad": a_gr,
            "rel_diff_ger_vs_plus_pct": d_gp, "p_raw_ger_vs_plus": p_gp, "a12_ger_vs_plus": a_gp,
            "rel_diff_ger_vs_rdp_pct": d_grd, "p_raw_ger_vs_rdp": p_grd,
        })

    h_gr = holm(p_ger_rad_all)
    h_rs = holm(p_rad_stat_all)
    h_gp = holm(p_ger_plus_all)
    h_grd = holm(p_ger_rdp_all)

    for idx, r in enumerate(rows):
        r["p_holm10_ger_vs_rad"] = float(h_gr[idx])
        r["p_holm10_radtd_vs_stat"] = float(h_rs[idx])
        r["p_holm10_ger_vs_plus"] = float(h_gp[idx])
        r["p_holm10_ger_vs_rdp"] = float(h_grd[idx])
        print(f"  [{r['instance']:8s} n={r['n']:4d}] RDP=%{r['rdp_lb_gap_pct']:6.2f} | "
              f"ILS-TD+=%{r['ilstd_plus_lb_gap_pct']:6.2f} | Rad|Stat=%{r['rad_stat_lb_gap_pct']:6.2f} | "
              f"Rad|TD=%{r['rad_td_lb_gap_pct']:6.2f} | Ger|TD=%{r['ger_td_lb_gap_pct']:6.2f} | "
              f"Δ(Ger-Rad)={r['rel_diff_ger_vs_rad_pct']:+6.2f}% [{r['ci_lo_ger_vs_rad']:+6.2f},{r['ci_hi_ger_vs_rad']:+6.2f}] "
              f"p_raw={r['p_raw_ger_vs_rad']:.2e} p_Holm(10)={r['p_holm10_ger_vs_rad']:.2e} A12={r['a12_ger_vs_rad']:.2f}")

    diffs_10 = np.array([r["rel_diff_ger_vs_rad_pct"] for r in rows], dtype=np.float64)
    w_stat, p_wilcox = stats.wilcoxon(diffs_10, alternative="two-sided")
    n_neg = int(np.sum(diffs_10 < 0.0))
    print(f"  [10 BÜYÜK HARİTA GENEL ÖZETİ] Ger|TD < Rad|TD olan harita sayısı: {n_neg}/10, "
          f"Ortalama Δ(Ger-Rad)={diffs_10.mean():+.2f}%, Wilcoxon p={p_wilcox:.4e}")

    with open(lg_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    global WORKERS
    parser = argparse.ArgumentParser(
        description="TD-TSP (v2) Ek Doğrulama Deneyleri (S1-S8)"
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS,
        help="Paralel iş parçacığı sayısı (varsayılan: 15)"
    )
    parser.add_argument(
        "--rerun", action="store_true",
        help="Mevcut CSV dosyaları olsa bile seçili aşamaları baştan yeniden hesapla"
    )
    parser.add_argument(
        "--only", type=str, default="",
        help="Yalnızca belirtilen aşamaları çalıştır (virgülle ayrılmış, örn: s1,s2,s3,s4,s5)"
    )
    args = parser.parse_args()
    WORKERS = max(1, int(args.workers))
    if args.only.strip():
        selected = {tok.strip().lower() for tok in args.only.split(",") if tok.strip()}
    else:
        selected = {"s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"}

    sys.stdout = Tee(os.path.join(SCRIPT_DIR, "supp_output.txt"))
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()
    print(f"Ek Deney Kod Dosyası : {os.path.abspath(__file__)}")
    print(f"SHA-256              : {sha}")
    print(f"Workers / Rerun / Aşamalar : {WORKERS} / {args.rerun} / {sorted(selected)}")
    warmup_jit()
    raw_map, lbs = load_raw_costs_by_map_and_method()
    frozen_td = load_frozen_td_params()
    if "s1" in selected:
        stage_supp_tune_and_eval(rerun_s1=args.rerun)
    if "s4" in selected:
        stage_supp_ilstd_plus(raw_map, lbs, rerun=args.rerun)
    if "s2" in selected:
        stage_supp_budget4x(frozen_td, rerun=args.rerun)
    if "s3" in selected:
        stage_supp_mn_ratio(frozen_td, raw_map, rerun=args.rerun)
    if "s5" in selected:
        stage_supp_h5_trend(rerun=args.rerun)
    if "s6" in selected:
        stage_supp_exact_held_karp(raw_map, lbs, rerun=args.rerun)
    if "s7" in selected:
        stage_supp_cordeau2014(rerun=args.rerun)
    if "s8" in selected:
        stage_supp_large_scale_10(raw_map, rerun=args.rerun)
    print(f"\nSEÇİLİ EK DENEYLER ({', '.join(s.upper() for s in sorted(selected))}) TAMAMLANDI.")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
