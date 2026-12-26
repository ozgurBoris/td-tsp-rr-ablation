#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
ZAMANA BAĞLI TSP (TD-TSP, FIFO-GARANTİLİ IGP MODELİ) İÇİN YIKIM VE YENİDEN İNŞA
3x2 ÇARPANSAL ABLASYON VE KARŞILAŞTIRMALI DENEY ÇERÇEVESİ (v2)
================================================================================
Zaman modeli (Ichoua, Gendreau ve Potvin, 2003 tipi; FIFO yapısal olarak garanti):
  Her (u, v) kenarı için zaman ekseni Z = 8 eşit uzunluklu (T_per / Z) bölgeye ayrılır.
  Kenara özgü faz kayması s_uv = 0.5 * (phi_u + phi_v) / (2*pi) ile bölge sınırları kaydırılır.
  k. bölgede birim mesafe başına geçiş süresi (pace):
      pace_k(u, v) = 1 + A_uv * g_k,   g_k = 0.5 + 0.5 * sin(2*pi * (k + 0.5) / Z),
      A_uv = 0.5 * (A_u + A_v),        A_u = alpha_scale * (1 + 1.8 * exp(-3 r_u^2)).
  Geçiş süresi, D[u, v] mesafesinin bölge sınırları boyunca parça parça sabit hızla
  katedilmesiyle hesaplanır. Hız her bölgede pozitif ve sonlu olduğundan varış zamanı
  çıkış zamanının kesin artan fonksiyonudur (FIFO).
  T_per = 1.0 * n * d_NN (d_NN: ortalama en yakın komşu mesafesi).

Bağımsız (dairesel olmayan) alt sınır:
  pace >= 1 + A_min * g_min  =>  C(pi) >= (1 + A_min * g_min) * OPT_statik(TSPLIB).

Yöntemler (10):
  Dış rakipler: ILS-TD (FIFO-budanmış tam TD 2-opt + Or-opt), SA-TD (önek önbellekli),
                ILS-Vekil (statik 2-opt), Memetik GA-Vekil.
  3x2 R&R ablasyonu: Yıkım {Rastgele, Radyal, Gerilim-Radyal} x Ekleme {Statik, TD-Saat}.

Komut satırı aşamaları:
  python td_rr_v2.py --stage selftest
  python td_rr_v2.py --stage tune   --runs 20 --workers 15
  python td_rr_v2.py --stage dev    --runs 30 --workers 15
  python td_rr_v2.py --stage test   --runs 30 --workers 15
  python td_rr_v2.py --stage alpha  --runs 20 --workers 15
================================================================================
"""

import os
import sys
import csv
import json
import math
import ctypes
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.stats import mannwhitneyu
from scipy.stats import t as student_t

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

if sys.platform.startswith("win"):
    _qpc = ctypes.windll.kernel32.QueryPerformanceCounter
    _qpc.argtypes = [ctypes.c_void_p]
    _qpc.restype = ctypes.c_int
    _freq = ctypes.c_int64()
    ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(_freq))
    _INV_FREQ = 1.0 / float(_freq.value)

    @njit(nogil=True, cache=False)
    def now():
        c = np.empty(1, dtype=np.int64)
        _qpc(c.ctypes.data)
        return c[0] * _INV_FREQ
else:
    _libc = ctypes.CDLL(None)
    _cgt = _libc.clock_gettime
    _cgt.argtypes = [ctypes.c_int, ctypes.c_void_p]
    _cgt.restype = ctypes.c_int
    _CLK = 6 if sys.platform == "darwin" else 1

    @njit(nogil=True, cache=False)
    def now():
        ts = np.empty(2, dtype=np.int64)
        _cgt(_CLK, ts.ctypes.data)
        return ts[0] + ts[1] * 1e-9

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INST_DIR = os.path.join(SCRIPT_DIR, "instances")
TUNED_JSON = os.path.join(SCRIPT_DIR, "tuned_params.json")

DEV_INSTANCES = ["eil51", "berlin52", "kroA100", "ch150", "a280", "lin318"]
TEST_INSTANCES = ["pcb442", "rat575", "pr1002"]
TUNE_INSTANCES = ["eil51", "kroA100"]
ALPHA_INSTANCES = ["eil51", "kroA100", "a280"]

# TSPLIB bilinen statik optimum tur uzunlukları (EUC_2D, nint)
OPT_STATIC = {
    "eil51": 426.0, "berlin52": 7542.0, "kroA100": 21282.0, "ch150": 6528.0,
    "a280": 2579.0, "lin318": 42029.0, "pcb442": 50778.0, "rat575": 6773.0,
    "pr1002": 259045.0,
}

K_CAND = 25        # ekleme aday listesi
K_RAD = 40         # radyal yıkım komşu listesi
K_LS = 10          # TD yerel arama aday listesi
Z_ZONES = 8
T_PER_FACTOR = 1.0
LEVELS = np.array([0.5 + 0.5 * math.sin(2.0 * math.pi * (k + 0.5) / Z_ZONES) for k in range(Z_ZONES)],
                  dtype=np.float64)
G_MIN = float(LEVELS.min())

MMAX_GRID = [12, 20, 28]
DEV0_GRID = [0.01, 0.02, 0.04]

RUIN_RANDOM, RUIN_RADIAL, RUIN_TENSION = 0, 1, 2


def time_budget_for_n(n):
    if n <= 60:
        return 1.0
    if n <= 160:
        return 2.0
    if n <= 300:
        return 5.0
    if n <= 400:
        return 7.0
    if n <= 800:
        return 10.0
    return 14.0


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def load_coords_and_dist(name):
    path = os.path.join(INST_DIR, f"{name}.tsp")
    coords = []
    in_coords = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("NODE_COORD_SECTION"):
                in_coords = True
                continue
            if s.startswith("EOF"):
                break
            if in_coords and s:
                parts = s.split()
                if len(parts) >= 3:
                    coords.append((float(parts[1]), float(parts[2])))
    P = np.ascontiguousarray(np.array(coords, dtype=np.float64))
    diff = P[:, None, :] - P[None, :, :]
    D = np.ascontiguousarray(np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5))
    return D, P


def build_cand_list(D, K):
    n = D.shape[0]
    k = min(K, n - 1)
    cand = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        order = np.argsort(D[i], kind="stable")
        order = order[order != i]
        cand[i] = order[:k]
    return np.ascontiguousarray(cand)


def build_td_params(D, P, alpha_scale=1.0):
    """IGP modeli parametreleri: düğüm faz kayması (periyot biriminde), genlik, T_per."""
    n = D.shape[0]
    xmin, ymin = P.min(axis=0)
    xmax, ymax = P.max(axis=0)
    nx_ = (P[:, 0] - xmin) / max(1.0, xmax - xmin)
    ny_ = (P[:, 1] - ymin) / max(1.0, ymax - ymin)
    shift = np.ascontiguousarray(1.7 * nx_ + 2.3 * ny_)   # = phi / (2*pi)
    cx = nx_ - 0.5
    cy = ny_ - 0.5
    rad = np.sqrt(cx * cx + cy * cy)
    amp = np.ascontiguousarray(alpha_scale * (1.0 + 1.8 * np.exp(-3.0 * rad * rad)))
    nn_step = np.sort(D + np.eye(n) * 1e18, axis=1)[:, 0].mean()
    T_period = float(T_PER_FACTOR * n * nn_step)
    return shift, amp, T_period


def lower_bound(name, amp):
    return (1.0 + float(amp.min()) * G_MIN) * OPT_STATIC[name]


# ==============================================================================
# 1. ÇEKİRDEK ZAMANA BAĞLI MALİYET
# ==============================================================================
@njit(nogil=True, cache=False)
def edge_travel_time(u, v, t0, D, shift, amp, T_period):
    d = D[u, v]
    if d <= 0.0:
        return 0.0
    A = 0.5 * (amp[u] + amp[v])
    if A <= 0.0:
        return d
    sz = 0.5 * (shift[u] + shift[v]) * Z_ZONES
    zl = T_period / Z_ZONES
    x = t0 / zl + sz
    k = int(math.floor(x))
    t = t0
    rem = d
    pace = 1.0
    for _ in range(1000000):
        pace = 1.0 + A * LEVELS[k % Z_ZONES]
        t_end = (k + 1 - sz) * zl
        span = t_end - t
        if span < 0.0:
            span = 0.0
        cap = span / pace
        if rem <= cap:
            return t + rem * pace - t0
        rem -= cap
        t = t_end
        k += 1
    return t + rem * pace - t0


@njit(nogil=True, cache=False)
def td_tour_cost(tour, D, shift, amp, T_period):
    n = tour.shape[0]
    start_idx = 0
    for i in range(n):
        if tour[i] == 0:
            start_idx = i
            break
    t_cur = 0.0
    for step in range(n):
        u = tour[(start_idx + step) % n]
        v = tour[(start_idx + step + 1) % n]
        t_cur += edge_travel_time(u, v, t_cur, D, shift, amp, T_period)
    return t_cur


@njit(nogil=True, cache=False)
def td_nearest_neighbor_tour(D, shift, amp, T_period):
    n = D.shape[0]
    tour = np.empty(n, dtype=np.int64)
    visited = np.zeros(n, dtype=np.uint8)
    tour[0] = 0
    visited[0] = 1
    curr = 0
    t_cur = 0.0
    for step in range(1, n):
        best_j, best_dt = -1, 1e30
        sec_j, sec_dt = -1, 1e30
        for j in range(n):
            if visited[j] == 0:
                dt = edge_travel_time(curr, j, t_cur, D, shift, amp, T_period)
                if dt < best_dt:
                    sec_dt = best_dt
                    sec_j = best_j
                    best_dt = dt
                    best_j = j
                elif dt < sec_dt:
                    sec_dt = dt
                    sec_j = j
        if sec_j != -1 and np.random.rand() < 0.20:
            best_j = sec_j
            best_dt = sec_dt
        tour[step] = best_j
        visited[best_j] = 1
        t_cur += best_dt
        curr = best_j
    return tour


@njit(nogil=True, cache=False)
def _reverse(tour, i, j):
    while i < j:
        tour[i], tour[j] = tour[j], tour[i]
        i += 1
        j -= 1


@njit(nogil=True, cache=False)
def double_bridge(tour):
    n = tour.shape[0]
    if n < 8:
        out = tour.copy()
        i = np.random.randint(1, n)
        j = np.random.randint(1, n)
        out[i], out[j] = out[j], out[i]
        return out
    q = n // 4
    a = np.random.randint(1, max(2, q))
    b = a + np.random.randint(1, max(2, q))
    c = b + np.random.randint(1, max(2, q))
    return np.concatenate((tour[:a], tour[c:], tour[b:c], tour[a:b]))


@njit(nogil=True, cache=False)
def ox_crossover(p1, p2):
    n = p1.shape[0]
    child = np.full(n, -1, dtype=np.int64)
    used = np.zeros(n, dtype=np.uint8)
    a = np.random.randint(0, n - 1)
    b = np.random.randint(a + 1, n)
    for k in range(a, b + 1):
        child[k] = p1[k]
        used[p1[k]] = 1
    pos = (b + 1) % n
    for k in range(n):
        city = p2[(b + 1 + k) % n]
        if used[city] == 0:
            child[pos] = city
            pos = (pos + 1) % n
    return child


@njit(nogil=True, cache=False)
def fast_2opt_static_surrogate(tour, D, cand_list, deadline, max_passes):
    n = tour.shape[0]
    K = cand_list.shape[1]
    pos = np.empty(n, dtype=np.int64)
    for idx in range(n):
        pos[tour[idx]] = idx
    improved = True
    passes = 0
    steps = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(n):
            steps += 1
            if (steps & 255) == 0 and now() >= deadline:
                return steps
            a = tour[i]
            b = tour[(i + 1) % n]
            dab = D[a, b]
            for c_idx in range(K):
                c = cand_list[a, c_idx]
                dac = D[a, c]
                if dac >= dab:
                    break
                j = pos[c]
                if j == i or j == (i + 1) % n or (j + 1) % n == i:
                    continue
                d = tour[(j + 1) % n]
                if dac + D[b, d] < dab + D[c, d] - 1e-9:
                    lo = i + 1 if i < j else j + 1
                    hi = j if i < j else i
                    _reverse(tour, lo, hi)
                    for k in range(lo, hi + 1):
                        pos[tour[k]] = k
                    b = tour[(i + 1) % n]
                    dab = D[a, b]
                    improved = True
    return steps


# ==============================================================================
# 2. 3x2 R&R ABLASYON ÇÖZÜCÜSÜ
#    ruin_mode: 0 = Rastgele, 1 = Radyal, 2 = Gerilim-Radyal ; conn_td: Statik / TD-Saat ekleme
# ==============================================================================
@njit(nogil=True, cache=False)
def compute_node_tension_and_arr(cn, cp, D, shift, amp, T_period, cand_list):
    n = D.shape[0]
    arr_t = np.zeros(n, dtype=np.float64)
    dt_edge = np.zeros(n, dtype=np.float64)
    tau = np.zeros(n, dtype=np.float64)
    u = 0
    t_cur = 0.0
    for _ in range(n):
        v = cn[u]
        arr_t[u] = t_cur
        dt = edge_travel_time(u, v, t_cur, D, shift, amp, T_period)
        dt_edge[u] = dt
        t_cur += dt
        u = v
    for u in range(n):
        p = cp[u]
        s = cn[u]
        ls = 0.5 * (D[u, cand_list[u, 0]] + D[u, cand_list[u, 1]]) + 1.0
        dt_ps = edge_travel_time(p, s, arr_t[p], D, shift, amp, T_period)
        detour = (dt_edge[p] + dt_edge[u]) - dt_ps
        if detour < 0.0:
            detour = 0.0
        tau[u] = (detour + 0.25 * (dt_edge[p] + dt_edge[u])) / ls
    return t_cur, arr_t, tau, dt_edge


@njit(nogil=True, cache=False)
def select_center(tau, removed, use_tension):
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
def solve_rr(D, shift, amp, T_period, cand_list, rad_list, time_limit, seed, mmax, dev0, ruin_mode, conn_td):
    np.random.seed(seed)
    t_start = now()
    deadline = t_start + time_limit
    n = D.shape[0]
    K = cand_list.shape[1]
    KR = rad_list.shape[1]
    cur = td_nearest_neighbor_tour(D, shift, amp, T_period)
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
    best_len, arr_t, tau, dt_edge = compute_node_tension_and_arr(cn, cp, D, shift, amp, T_period, cand_list)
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
        c0 = select_center(tau, removed, ruin_mode == 2)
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
                u_rnd = select_center(tau, removed, False)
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
                w_dt[p] = edge_travel_time(p, s, w_arr[p], D, shift, amp, T_period)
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
                            raw_dl = D[p, c] + D[c, v] - w_dt[p]
                            if raw_dl < best_d:
                                tp = w_arr[p]
                                dt_pc = edge_travel_time(p, c, tp, D, shift, amp, T_period)
                                tc = tp + dt_pc
                                dt_cv = edge_travel_time(c, v, tc, D, shift, amp, T_period)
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
                            raw_dl = D[v, c] + D[c, s] - w_dt[v]
                            if raw_dl < best_d:
                                tv = w_arr[v]
                                dt_vc = edge_travel_time(v, c, tv, D, shift, amp, T_period)
                                tc2 = tv + dt_vc
                                dt_cs = edge_travel_time(c, s, tc2, D, shift, amp, T_period)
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
                    best_dt_ac = edge_travel_time(ba, c, w_arr[ba], D, shift, amp, T_period)
                    best_tc = w_arr[ba] + best_dt_ac
                    best_dt_cb = edge_travel_time(c, bb, best_tc, D, shift, amp, T_period)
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
        f = td_tour_cost(cand_tour, D, shift, amp, T_period)
        if f <= best_len * (1.0 + dev):
            for i in range(n):
                cn[i] = wn[i]
                cp[i] = wp[i]
            _, arr_t, tau, dt_edge = compute_node_tension_and_arr(cn, cp, D, shift, amp, T_period, cand_list)
            if f < best_len - 1e-9:
                best_len = f
                best_tour = cand_tour.copy()
    return best_len, it, best_tour


# ==============================================================================
# 3. DIŞ RAKİPLER
# ==============================================================================
@njit(nogil=True, cache=False)
def compute_arr_from(tour, arr, start, D, shift, amp, T_period):
    """arr[k]: tour[k] düğümüne varış (arr[0]=0), arr[n]: depoya dönüş = tur süresi."""
    n = tour.shape[0]
    t = arr[start]
    for k in range(start, n):
        u = tour[k]
        v = tour[k + 1] if k + 1 < n else tour[0]
        t += edge_travel_time(u, v, t, D, shift, amp, T_period)
        arr[k + 1] = t


@njit(nogil=True, cache=False)
def eval_2opt_arrival(tour, arr, lo, hi, D, shift, amp, T_period):
    """tour[lo+1..hi] ters çevrildiğinde hi+1 konumundaki düğüme (veya depoya dönüşe) yeni varış."""
    n = tour.shape[0]
    t = arr[lo]
    prev = tour[lo]
    for k in range(hi, lo, -1):
        t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
        prev = tour[k]
    nxt = tour[hi + 1] if hi + 1 < n else tour[0]
    t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
    return t


@njit(nogil=True, cache=False)
def eval_oropt_arrival(tour, arr, i, L, q, D, shift, amp, T_period):
    """tour[i..i+L-1] segmentini q konumundan sonra (ileri yönlü) taşıma; (yeni varış, karşılaştırma indeksi)."""
    n = tour.shape[0]
    if q > i + L - 1:
        t = arr[i - 1]
        prev = tour[i - 1]
        for k in range(i + L, q + 1):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            prev = tour[k]
        for k in range(i, i + L):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            prev = tour[k]
        nxt = tour[q + 1] if q + 1 < n else tour[0]
        t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
        return t, q + 1
    else:
        t = arr[q]
        prev = tour[q]
        for k in range(i, i + L):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            prev = tour[k]
        for k in range(q + 1, i):
            t += edge_travel_time(prev, tour[k], t, D, shift, amp, T_period)
            prev = tour[k]
        nxt = tour[i + L] if i + L < n else tour[0]
        t += edge_travel_time(prev, nxt, t, D, shift, amp, T_period)
        return t, i + L


@njit(nogil=True, cache=False)
def apply_oropt(tour, pos, buf, i, L, q):
    for k in range(L):
        buf[k] = tour[i + k]
    if q > i + L - 1:
        for k in range(i + L, q + 1):
            tour[k - L] = tour[k]
        for k in range(L):
            tour[q - L + 1 + k] = buf[k]
        lo, hi = i, q
    else:
        for k in range(i - 1, q, -1):
            tour[k + L] = tour[k]
        for k in range(L):
            tour[q + 1 + k] = buf[k]
        lo, hi = q + 1, i + L - 1
    for k in range(lo, hi + 1):
        pos[tour[k]] = k
    return lo


@njit(nogil=True, cache=False)
def td_local_search_fifo(tour, arr, pos, buf, D, shift, amp, T_period, cand_list, deadline):
    """
    FIFO-budanmış kesin TD yerel arama (2-opt + Or-opt, ilk-iyileştirme).
    FIFO altında değişen bölgenin hemen ardındaki düğüme daha erken varılıyorsa
    tur süresi kesin olarak azalır; bu yüzden son-ek taraması gerekmez.
    Dönüş: (değerlendirme sayısı, süre doldu mu)
    """
    n = tour.shape[0]
    KL = min(K_LS, cand_list.shape[1])
    ev = 0
    improved = True
    while improved:
        improved = False
        for i in range(n):
            jj = 0
            while jj < KL:
                ev += 1
                if (ev & 127) == 0 and now() >= deadline:
                    return ev, True
                a = tour[i]
                c = cand_list[a, jj]
                p = pos[c]
                jj += 1
                if p > i + 1:
                    lo, hi = i, p
                elif p < i - 1:
                    lo, hi = p, i
                else:
                    continue
                t_new = eval_2opt_arrival(tour, arr, lo, hi, D, shift, amp, T_period)
                if t_new < arr[hi + 1] - 1e-7:
                    _reverse(tour, lo + 1, hi)
                    for k in range(lo + 1, hi + 1):
                        pos[tour[k]] = k
                    compute_arr_from(tour, arr, lo, D, shift, amp, T_period)
                    improved = True
        for i in range(1, n):
            moved = False
            for L in range(1, 4):
                if moved or i + L - 1 > n - 1:
                    break
                for jj in range(KL):
                    for variant in range(2):
                        ev += 1
                        if (ev & 127) == 0 and now() >= deadline:
                            return ev, True
                        if variant == 0:
                            q = pos[cand_list[tour[i], jj]]
                        else:
                            q = pos[cand_list[tour[i + L - 1], jj]] - 1
                        if q < 0 or (q >= i - 1 and q <= i + L - 1):
                            continue
                        t_new, cmp_idx = eval_oropt_arrival(tour, arr, i, L, q, D, shift, amp, T_period)
                        if t_new < arr[cmp_idx] - 1e-7:
                            lo = apply_oropt(tour, pos, buf, i, L, q)
                            start = lo - 1 if lo >= 1 else 0
                            compute_arr_from(tour, arr, start, D, shift, amp, T_period)
                            improved = True
                            moved = True
                            break
                    if moved:
                        break
    return ev, False


@njit(nogil=True, cache=False)
def _init_tour_state(tour, arr, pos, D, shift, amp, T_period):
    n = tour.shape[0]
    for k in range(n):
        pos[tour[k]] = k
    arr[0] = 0.0
    compute_arr_from(tour, arr, 0, D, shift, amp, T_period)


@njit(nogil=True, cache=False)
def run_ils_td(D, shift, amp, T_period, cand_list, time_limit, seed):
    """ILS-TD: FIFO-budanmış kesin TD 2-opt + Or-opt + Double Bridge + iyileşme kabulü."""
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    buf = np.empty(4, dtype=np.int64)
    best = td_nearest_neighbor_tour(D, shift, amp, T_period)
    _init_tour_state(best, arr, pos, D, shift, amp, T_period)
    ev, _ = td_local_search_fifo(best, arr, pos, buf, D, shift, amp, T_period, cand_list, deadline)
    best_len = arr[n]
    while now() < deadline:
        cand = double_bridge(best)
        _init_tour_state(cand, arr, pos, D, shift, amp, T_period)
        e2, _ = td_local_search_fifo(cand, arr, pos, buf, D, shift, amp, T_period, cand_list, deadline)
        ev += e2
        if arr[n] < best_len - 1e-9:
            best_len = arr[n]
            best = cand.copy()
    best_len = td_tour_cost(best, D, shift, amp, T_period)
    return best_len, ev, best


@njit(nogil=True, cache=False)
def run_sa_td(D, shift, amp, T_period, cand_list, time_limit, seed):
    """SA-TD: önek önbellekli kesin TD 2-opt; iyileşmede FIFO kısayolu, kötüleşmede son-ek taraması."""
    np.random.seed(seed)
    t_start = now()
    deadline = t_start + time_limit
    n = D.shape[0]
    KL = min(K_LS, cand_list.shape[1])
    tour = td_nearest_neighbor_tour(D, shift, amp, T_period)
    arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    _init_tour_state(tour, arr, pos, D, shift, amp, T_period)
    cur_len = arr[n]
    best_len = cur_len
    best_tour = tour.copy()
    avg_edge = cur_len / n
    T_init = avg_edge * 0.15
    T_ratio = (avg_edge * 0.0005) / T_init
    temp = T_init
    step = 0
    while True:
        step += 1
        if (step & 63) == 0:
            t_now = now()
            if t_now >= deadline:
                break
            prog = min(1.0, (t_now - t_start) / time_limit)
            temp = T_init * (T_ratio ** prog)
        i = np.random.randint(0, n)
        c = cand_list[tour[i], np.random.randint(0, KL)]
        p = pos[c]
        if p > i + 1:
            lo, hi = i, p
        elif p < i - 1:
            lo, hi = p, i
        else:
            continue
        t_new = eval_2opt_arrival(tour, arr, lo, hi, D, shift, amp, T_period)
        accept = False
        if t_new < arr[hi + 1] - 1e-9:
            accept = True
        else:
            t = t_new
            for k in range(hi + 1, n):
                u = tour[k]
                v = tour[k + 1] if k + 1 < n else tour[0]
                t += edge_travel_time(u, v, t, D, shift, amp, T_period)
            diff = t - cur_len
            if np.random.rand() < math.exp(-diff / (temp + 1e-12)):
                accept = True
        if accept:
            _reverse(tour, lo + 1, hi)
            for k in range(lo + 1, hi + 1):
                pos[tour[k]] = k
            compute_arr_from(tour, arr, lo, D, shift, amp, T_period)
            cur_len = arr[n]
            if cur_len < best_len - 1e-9:
                best_len = cur_len
                best_tour = tour.copy()
    best_len = td_tour_cost(best_tour, D, shift, amp, T_period)
    return best_len, step, best_tour


@njit(nogil=True, cache=False)
def run_ils_surrogate(D, shift, amp, T_period, cand_list, time_limit, seed):
    np.random.seed(seed)
    deadline = now() + time_limit
    best = td_nearest_neighbor_tour(D, shift, amp, T_period)
    best_len = td_tour_cost(best, D, shift, amp, T_period)
    cur = best.copy()
    ev = fast_2opt_static_surrogate(cur, D, cand_list, deadline, 30)
    L0 = td_tour_cost(cur, D, shift, amp, T_period)
    if L0 < best_len:
        best_len = L0
        best = cur.copy()
    while now() < deadline:
        cand = double_bridge(best)
        ev += fast_2opt_static_surrogate(cand, D, cand_list, deadline, 20)
        L = td_tour_cost(cand, D, shift, amp, T_period)
        if L < best_len - 1e-6:
            best = cand
            best_len = L
    return best_len, ev, best


@njit(nogil=True, cache=False)
def run_memetic_surrogate(D, shift, amp, T_period, cand_list, time_limit, seed):
    np.random.seed(seed)
    deadline = now() + time_limit
    n = D.shape[0]
    pop_sz = 20
    pop = np.empty((pop_sz, n), dtype=np.int64)
    fit = np.full(pop_sz, 1e300, dtype=np.float64)
    ev = 0
    filled = 0
    for k in range(pop_sz):
        t = td_nearest_neighbor_tour(D, shift, amp, T_period)
        ev += fast_2opt_static_surrogate(t, D, cand_list, deadline, 15)
        pop[k] = t
        fit[k] = td_tour_cost(t, D, shift, amp, T_period)
        filled += 1
        if now() >= deadline:
            break
    for k in range(filled, pop_sz):
        pop[k] = pop[0]
        fit[k] = fit[0]
    g = np.argmin(fit)
    best_len = fit[g]
    best_tour = pop[g].copy()
    while now() < deadline:
        i1, i2 = np.random.randint(0, pop_sz), np.random.randint(0, pop_sz)
        p1 = pop[i1] if fit[i1] < fit[i2] else pop[i2]
        j1, j2 = np.random.randint(0, pop_sz), np.random.randint(0, pop_sz)
        p2 = pop[j1] if fit[j1] < fit[j2] else pop[j2]
        child = ox_crossover(p1, p2)
        if np.random.rand() < 0.25:
            child = double_bridge(child)
        ev += fast_2opt_static_surrogate(child, D, cand_list, deadline, 15)
        f = td_tour_cost(child, D, shift, amp, T_period)
        w = np.argmax(fit)
        if f < fit[w] - 1e-6:
            pop[w] = child
            fit[w] = f
            if f < best_len - 1e-6:
                best_len = f
                best_tour = child.copy()
    return best_len, ev, best_tour


# ==============================================================================
# 4. YÖNTEM KAYDI
# ==============================================================================
METHODS = [
    # (kısa ad, uzun ad, tür, fonksiyon kimliği, ruin_mode, conn_td)
    ("ILS-TD", "ILS-TD (FIFO-budanmış kesin TD 2-opt + Or-opt)", "dis", "ils_td", -1, False),
    ("SA-TD", "SA-TD (önek önbellekli kesin TD 2-opt)", "dis", "sa_td", -1, False),
    ("ILS-Vekil", "ILS-Vekil (statik 2-opt + TD kabul)", "dis", "ils_sur", -1, False),
    ("MGA-Vekil", "Memetik GA-Vekil (OX + statik 2-opt)", "dis", "mga_sur", -1, False),
    ("RR[Rast|Stat]", "R&R [Rastgele yıkım | Statik ekleme]", "rr", "rr", RUIN_RANDOM, False),
    ("RR[Rast|TD]", "R&R [Rastgele yıkım | TD-saat ekleme]", "rr", "rr", RUIN_RANDOM, True),
    ("RR[Rad|Stat]", "R&R [Radyal yıkım | Statik ekleme] (Standart R&R)", "rr", "rr", RUIN_RADIAL, False),
    ("RR[Rad|TD]", "R&R [Radyal yıkım | TD-saat ekleme] (CA-R&R adayı)", "rr", "rr", RUIN_RADIAL, True),
    ("RR[Ger|Stat]", "R&R [Gerilim-radyal yıkım | Statik ekleme]", "rr", "rr", RUIN_TENSION, False),
    ("RR[Ger|TD]", "R&R [Gerilim-radyal yıkım | TD-saat ekleme] (TG-R&R adayı)", "rr", "rr", RUIN_TENSION, True),
]
METHOD_IDX = {m[0]: i for i, m in enumerate(METHODS)}


def run_method(mi, D, shift, amp, Tp, cand, rad, budget, seed, mmax, dev0):
    short, _, _, fid, ruin, conn = METHODS[mi]
    if fid == "ils_td":
        return run_ils_td(D, shift, amp, Tp, cand, budget, seed)
    if fid == "sa_td":
        return run_sa_td(D, shift, amp, Tp, cand, budget, seed)
    if fid == "ils_sur":
        return run_ils_surrogate(D, shift, amp, Tp, cand, budget, seed)
    if fid == "mga_sur":
        return run_memetic_surrogate(D, shift, amp, Tp, cand, budget, seed)
    return solve_rr(D, shift, amp, Tp, cand, rad, budget, seed, mmax, dev0, ruin, conn)


# ==============================================================================
# 5. İSTATİSTİK
# ==============================================================================
def validate_tour(tour, n, reported_len, D, shift, amp, Tp):
    if tour.shape[0] != n:
        return False
    seen = np.zeros(n, dtype=np.int64)
    for x in tour:
        if x < 0 or x >= n or seen[x] == 1:
            return False
        seen[x] = 1
    true_len = td_tour_cost(tour, D, shift, amp, Tp)
    return abs(true_len - reported_len) <= 1e-6 * max(1.0, abs(true_len))


def a12(x, y):
    """P(x < y) + 0.5 P(x = y): x'in (küçük maliyet = iyi) y'den iyi olma olasılığı."""
    x = np.asarray(x)
    y = np.asarray(y)
    wins = (x[:, None] < y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()
    return float(wins) / (len(x) * len(y))


def holm(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, pvals[idx] * (m - rank))
        running = max(running, v)
        adj[idx] = running
    return adj


def mwu_p(x, y):
    if np.all(np.asarray(x) == np.asarray(x)[0]) and np.all(np.asarray(y) == np.asarray(x)[0]):
        return 1.0
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def rel_diff_ci(x, y, B=10000, seed=12345):
    """(mean(x) - mean(y)) / mean(y) * 100 ve bootstrap %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    y = np.asarray(y)
    est = (x.mean() - y.mean()) / y.mean() * 100.0
    bx = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    by = rng.choice(y, size=(B, len(y)), replace=True).mean(axis=1)
    bs = (bx - by) / by * 100.0
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def tost_p(x, y, margin_rel=0.01):
    """Welch TOST: |mean(x) - mean(y)| < margin_rel * mean(y) eşdeğerlik testi."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    delta = margin_rel * y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    if se <= 0:
        return 0.0 if abs(x.mean() - y.mean()) < delta else 1.0
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean()
    p1 = 1.0 - student_t.cdf((diff + delta) / se, df)
    p2 = student_t.cdf((diff - delta) / se, df)
    return float(max(p1, p2))


def load_tuned():
    if not os.path.exists(TUNED_JSON):
        print("HATA: tuned_params.json bulunamadı. Önce --stage tune çalıştırılmalıdır.")
        sys.exit(1)
    with open(TUNED_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    return int(d["mmax"]), float(d["dev0"])


def prepare_instance(name, alpha=1.0):
    D, P = load_coords_and_dist(name)
    shift, amp, Tp = build_td_params(D, P, alpha)
    cand = build_cand_list(D, K_CAND)
    rad = build_cand_list(D, K_RAD)
    lb = lower_bound(name, amp)
    return D, P, shift, amp, Tp, cand, rad, lb


def warmup_jit():
    D, P, shift, amp, Tp, cand, rad, lb = prepare_instance("eil51")
    for mi in range(len(METHODS)):
        run_method(mi, D, shift, amp, Tp, cand, rad, 0.05, 1, 20, 0.02)


def run_tasks(tasks, workers):
    """tasks: (anahtar, çağrılabilir) listesi; tek havuz, sabit eşzamanlılık."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [(k, ex.submit(fn)) for k, fn in tasks]
        return {k: f.result() for k, f in futs}


# ==============================================================================
# 6. AŞAMALAR
# ==============================================================================
def run_selftest():
    print("=" * 96)
    print("AŞAMA: SELFTEST (FIFO, alt sınır, önbellek, FIFO-budama doğruluğu, tur geçerliliği)")
    print("=" * 96)
    warmup_jit()
    errors = 0
    rng = np.random.default_rng(2026)

    # (1) FIFO ve alt sınır: rastgele kenar/zaman çiftleri
    n_fifo, bad_fifo, bad_lb = 0, 0, 0
    for name in ["eil51", "berlin52", "kroA100"]:
        for al in [0.5, 1.0, 2.0]:
            D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, al)
            n = D.shape[0]
            amin = float(amp.min())
            for _ in range(20000):
                u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
                if u == v:
                    continue
                t0 = float(rng.uniform(0, 5 * Tp))
                dl = float(rng.uniform(0, 0.05 * Tp))
                a1 = t0 + edge_travel_time(u, v, t0, D, shift, amp, Tp)
                a2 = t0 + dl + edge_travel_time(u, v, t0 + dl, D, shift, amp, Tp)
                n_fifo += 1
                if a2 < a1 - 1e-9:
                    bad_fifo += 1
                if edge_travel_time(u, v, t0, D, shift, amp, Tp) < D[u, v] * (1.0 + amin * G_MIN) - 1e-9:
                    bad_lb += 1
    errors += bad_fifo + bad_lb
    print(f"(1) FIFO kontrolü (a(t+δ) >= a(t))        : {n_fifo - bad_fifo} / {n_fifo} geçti")
    print(f"    Alt sınır kontrolü (dt >= D(1+Amin·gmin)): {n_fifo - bad_lb} / {n_fifo} geçti")

    # (2) Önbellek varış zamanı == tam tur maliyeti
    D, P, shift, amp, Tp, cand, rad, lb = prepare_instance("eil51", 1.0)
    n = D.shape[0]
    ok2 = 0
    for trial in range(500):
        t = np.concatenate(([0], 1 + rng.permutation(n - 1))).astype(np.int64)
        cn = np.empty(n, dtype=np.int64)
        cp = np.empty(n, dtype=np.int64)
        for i in range(n):
            cn[t[i]] = t[(i + 1) % n]
            cp[t[i]] = t[(i - 1) % n]
        c_inc, arr_t, tau, dt_edge = compute_node_tension_and_arr(cn, cp, D, shift, amp, Tp, cand)
        c_full = td_tour_cost(t, D, shift, amp, Tp)
        if abs(c_inc - c_full) <= 1e-6 and np.all(tau >= 0.0) and np.all(dt_edge > 0.0):
            ok2 += 1
    errors += 500 - ok2
    print(f"(2) Önbellek varış zamanı = tam tur maliyeti : {ok2} / 500 geçti")

    # (3) FIFO-budama doğruluğu: öngörülen yön == tam tur maliyet farkının yönü
    ok3, tot3 = 0, 0
    arr = np.zeros(n + 1, dtype=np.float64)
    pos = np.empty(n, dtype=np.int64)
    for trial in range(300):
        t = np.concatenate(([0], 1 + rng.permutation(n - 1))).astype(np.int64)
        _init_tour_state(t, arr, pos, D, shift, amp, Tp)
        base = td_tour_cost(t, D, shift, amp, Tp)
        # 2-opt
        lo = int(rng.integers(0, n - 2))
        hi = int(rng.integers(lo + 2, n))
        t_new = eval_2opt_arrival(t, arr, lo, hi, D, shift, amp, Tp)
        t2 = t.copy()
        _reverse(t2, lo + 1, hi)
        full = td_tour_cost(t2, D, shift, amp, Tp)
        pred_imp = t_new < arr[hi + 1] - 1e-9
        true_imp = full < base - 1e-9
        tot3 += 1
        if pred_imp == true_imp or abs(full - base) < 1e-7:
            ok3 += 1
        # Or-opt
        L = int(rng.integers(1, 4))
        i = int(rng.integers(1, n - L + 1))
        q = int(rng.integers(0, n))
        if not (q >= i - 1 and q <= i + L - 1):
            t_new, ci = eval_oropt_arrival(t, arr, i, L, q, D, shift, amp, Tp)
            t3 = t.copy()
            pos3 = pos.copy()
            buf = np.empty(4, dtype=np.int64)
            apply_oropt(t3, pos3, buf, i, L, q)
            full = td_tour_cost(t3, D, shift, amp, Tp)
            perm_ok = np.array_equal(np.sort(t3), np.arange(n)) and all(pos3[t3[k]] == k for k in range(n))
            pred_imp = t_new < arr[ci] - 1e-9
            true_imp = full < base - 1e-9
            tot3 += 1
            if perm_ok and (pred_imp == true_imp or abs(full - base) < 1e-7):
                ok3 += 1
    errors += tot3 - ok3
    print(f"(3) FIFO-budama yön doğruluğu (2-opt+Or-opt): {ok3} / {tot3} geçti")

    # (4) Tüm yöntemlerde tur geçerliliği ve alt sınır
    ok4, tot4 = 0, 0
    for name in ["eil51", "kroA100"]:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, 1.0)
        n = D.shape[0]
        for mi in range(len(METHODS)):
            for seed in [101, 202]:
                L, ev, tr = run_method(mi, D, shift, amp, Tp, cand, rad, 0.2, seed, 20, 0.02)
                tot4 += 1
                if validate_tour(tr, n, L, D, shift, amp, Tp) and L >= lb - 1e-6:
                    ok4 += 1
    errors += tot4 - ok4
    print(f"(4) Yöntem tur geçerliliği ve C >= LB       : {ok4} / {tot4} geçti")

    # (5) Bilgi: eski (v1) sinüzoidal modelde FIFO ihlal oranı (5-NN kenarları)
    print("(5) Bilgi — v1 sürekli sinüs modelinde FIFO ihlali (D·Ā·π/T_v1 > 1, 5-NN kenarları):")
    for name in DEV_INSTANCES:
        D, P = load_coords_and_dist(name)
        n = D.shape[0]
        c5 = build_cand_list(D, 5)
        _, amp1, _ = build_td_params(D, P, 1.0)
        nn_step = np.sort(D + np.eye(n) * 1e18, axis=1)[:, 0].mean()
        T_v1 = 0.45 * n * nn_step
        rates = []
        for al in [1.0, 2.0]:
            a = amp1 * al
            Ab = 0.5 * (a[:, None] + a[c5])
            bad = (D[np.arange(n)[:, None], c5] * Ab * math.pi / T_v1 > 1.0).mean() * 100.0
            rates.append(f"α={al}: %{bad:5.1f}")
        print(f"    {name:9s} " + " | ".join(rates))

    print(f"Toplam hata sayısı: {errors}")
    if errors > 0:
        print("SONUÇ: BAŞARISIZ")
        sys.exit(1)
    print("SONUÇ: BAŞARILI (0 hata)")


def run_tune(runs, workers):
    print("=" * 96)
    print(f"AŞAMA: TUNE (RR[Rad|TD] güçlü tabanı | ızgara mmax={MMAX_GRID} x dev0={DEV0_GRID} | runs={runs}, workers={workers})")
    print("=" * 96)
    warmup_jit()
    seeds = [5000000 + 7000 + 97 * r for r in range(runs)]
    mi = METHOD_IDX["RR[Rad|TD]"]
    scores = {(m, d): [] for m in MMAX_GRID for d in DEV0_GRID}
    for name in TUNE_INSTANCES:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        budget = time_budget_for_n(D.shape[0])
        tasks = []
        for r, s in enumerate(seeds):
            for m in MMAX_GRID:
                for d in DEV0_GRID:
                    tasks.append(((m, d, r), (lambda s=s, m=m, d=d:
                                              run_method(mi, D, shift, amp, Tp, cand, rad, budget, s, m, d))))
        res = run_tasks(tasks, workers)
        print(f"\n[{name}] n={D.shape[0]} | bütçe={budget:.1f}s | LB={lb:.1f}")
        for m in MMAX_GRID:
            for d in DEV0_GRID:
                vals = np.array([res[(m, d, r)][0] for r in range(runs)])
                g = (vals / lb - 1.0) * 100.0
                scores[(m, d)].append(float(g.mean()))
                print(f"  mmax={m:2d}, dev0={d:.2f} -> ort. maliyet={vals.mean():12.2f} | %LB-fazla={g.mean():7.3f}")
    print("\nİKİ HARİTA ORTALAMASI (%LB-fazla):")
    best, best_v = None, 1e30
    for k in sorted(scores):
        v = float(np.mean(scores[k]))
        print(f"  mmax={k[0]:2d}, dev0={k[1]:.2f} -> {v:7.3f}")
        if v < best_v:
            best_v, best = v, k
    with open(TUNED_JSON, "w", encoding="utf-8") as f:
        json.dump({"mmax": best[0], "dev0": best[1], "score_mean_lb_gap_pct": best_v,
                   "tuned_on": TUNE_INSTANCES, "tuned_method": "RR[Rad|TD]"}, f, indent=2)
    print(f"SEÇİLEN PARAMETRE (otomatik argmin, tüm 6 R&R koluna uygulanır): mmax={best[0]}, dev0={best[1]:.2f}")
    print(f"Kaydedildi: {TUNED_JSON}")


ABL_TESTS = [
    ("B|Rast", "RR[Rast|TD]", "RR[Rast|Stat]"),
    ("B|Rad", "RR[Rad|TD]", "RR[Rad|Stat]"),
    ("B|Ger", "RR[Ger|TD]", "RR[Ger|Stat]"),
    ("Yer|Stat", "RR[Rad|Stat]", "RR[Rast|Stat]"),
    ("Yer|TD", "RR[Rad|TD]", "RR[Rast|TD]"),
    ("Ger|Stat", "RR[Ger|Stat]", "RR[Rad|Stat]"),
    ("Ger|TD", "RR[Ger|TD]", "RR[Rad|TD]"),
]
EXT_CANDIDATES = ["RR[Rad|TD]", "RR[Ger|TD]"]
EXTERNALS = ["ILS-TD", "SA-TD", "ILS-Vekil", "MGA-Vekil"]


def run_benchmark_stage(stage, instances, runs, workers):
    mmax, dev0 = load_tuned()
    print("=" * 120)
    print(f"AŞAMA: {stage.upper()} | Haritalar={instances} | Koşu={runs} | İşçi={workers} | mmax={mmax}, dev0={dev0:.2f}")
    print("=" * 120)
    warmup_jit()
    offset = 2000000 if stage == "dev" else 3000000
    seeds = [offset + 1000 * (r + 1) for r in range(runs)]
    raw_rows, sum_rows, test_rows = [], [], []
    total_invalid, total_below_lb = 0, 0
    conf_store = {}

    for name in instances:
        D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name)
        n = D.shape[0]
        budget = time_budget_for_n(n)
        tasks = []
        order = 0
        for r, s in enumerate(seeds):
            for mi in range(len(METHODS)):
                tasks.append(((mi, r), (lambda mi=mi, s=s:
                                        run_method(mi, D, shift, amp, Tp, cand, rad, budget, s, mmax, dev0))))
        res = run_tasks(tasks, workers)
        vals = {}
        evals = {}
        for mi, m in enumerate(METHODS):
            v = np.empty(runs)
            e = np.empty(runs)
            for r in range(runs):
                L, ev, tr = res[(mi, r)]
                ok = validate_tour(tr, n, L, D, shift, amp, Tp)
                total_invalid += 0 if ok else 1
                total_below_lb += 1 if L < lb - 1e-6 else 0
                v[r] = L
                e[r] = ev
                task_idx = r * len(METHODS) + mi
                raw_rows.append({"stage": stage, "instance": name, "n": n, "budget_s": budget,
                                 "method": m[0], "run": r, "seed": seeds[r], "task_order": task_idx,
                                 "wave": task_idx // workers, "cost": float(L), "evals": int(ev),
                                 "valid": int(ok), "lb": lb})
            vals[m[0]] = v
            evals[m[0]] = e
        ref_best = min(v.min() for v in vals.values())
        best_c = min(vals[k].min() for k in vals)
        waves_c = best_c / Tp

        # Dış rakip ailesi (harita içi 8 test)
        ext_keys, ext_p = [], []
        for cnd in EXT_CANDIDATES:
            for ext in EXTERNALS:
                ext_keys.append((cnd, ext))
                ext_p.append(mwu_p(vals[cnd], vals[ext]))
        ext_adj = holm(ext_p)
        # Ablasyon ailesi (harita içi 7 test)
        abl_p = [mwu_p(vals[a], vals[b]) for _, a, b in ABL_TESTS]
        abl_adj = holm(abl_p)

        print(f"\n[{name}] n={n} | bütçe={budget:.1f}s | T_per={Tp:.1f} | LB={lb:.1f} | ref_best={ref_best:.1f} "
              f"| dalga sayısı C_best/T_per={waves_c:.2f}")
        print("-" * 120)
        print(f"{'Yöntem':58s} | {'Ort%LB':>8s} | {'SS':>6s} | {'Enİyi%LB':>8s} | {'Ort%ref':>8s} | {'Ort.Eval':>11s} | {'Eval oranı(2.yarı/1.yarı)':>10s}")
        print("-" * 120)
        for mi, m in enumerate(METHODS):
            v = vals[m[0]]
            g = (v / lb - 1.0) * 100.0
            gr = (v / ref_best - 1.0) * 100.0
            e = evals[m[0]]
            half = runs // 2
            e_ratio = float(e[half:].mean() / max(1.0, e[:half].mean()))
            print(f"{m[1]:58s} | {g.mean():8.2f} | {g.std(ddof=1):6.2f} | {g.min():8.2f} | {gr.mean():8.2f} | "
                  f"{e.mean():11.0f} | {e_ratio:10.2f}")
            sum_rows.append({"stage": stage, "instance": name, "n": n, "budget_s": budget, "lb": lb,
                             "ref_best": ref_best, "T_per": Tp, "method": m[0],
                             "mean_cost": float(v.mean()), "sd_cost": float(v.std(ddof=1)),
                             "mean_lb_gap_pct": float(g.mean()), "sd_lb_gap_pct": float(g.std(ddof=1)),
                             "best_lb_gap_pct": float(g.min()), "median_lb_gap_pct": float(np.median(g)),
                             "mean_ref_gap_pct": float(gr.mean()), "mean_evals": float(e.mean()),
                             "evals_ratio_2nd_1st_half": e_ratio})
        print("  Dış rakip karşılaştırmaları (harita içi 8'li Holm; Δ% = (aday - rakip)/rakip, negatif = aday iyi):")
        for k, (cnd, ext) in enumerate(ext_keys):
            est, lo, hi = rel_diff_ci(vals[cnd], vals[ext])
            aa = a12(vals[cnd], vals[ext])
            print(f"    {cnd:12s} vs {ext:10s}: Δ={est:+7.2f}% [{lo:+7.2f}, {hi:+7.2f}] | p={ext_p[k]:.2e} | "
                  f"p_Holm={ext_adj[k]:.2e} | A12={aa:.2f}")
            test_rows.append({"stage": stage, "instance": name, "family": "dis-rakip(8)", "test": f"{cnd} vs {ext}",
                              "a": cnd, "b": ext, "rel_diff_pct": est, "ci_lo": lo, "ci_hi": hi,
                              "p_raw": ext_p[k], "p_holm": ext_adj[k], "a12": aa})
        print("  3x2 ablasyon karşılaştırmaları (harita içi 7'li Holm; Δ% = (a - b)/b):")
        for k, (lab, a_, b_) in enumerate(ABL_TESTS):
            est, lo, hi = rel_diff_ci(vals[a_], vals[b_])
            aa = a12(vals[a_], vals[b_])
            print(f"    {lab:9s} {a_:13s} vs {b_:13s}: Δ={est:+7.2f}% [{lo:+7.2f}, {hi:+7.2f}] | p={abl_p[k]:.2e} | "
                  f"p_Holm={abl_adj[k]:.2e} | A12={aa:.2f}")
            test_rows.append({"stage": stage, "instance": name, "family": "ablasyon(7)", "test": lab,
                              "a": a_, "b": b_, "rel_diff_pct": est, "ci_lo": lo, "ci_hi": hi,
                              "p_raw": abl_p[k], "p_holm": abl_adj[k], "a12": aa})
        conf_store[name] = vals

    # Doğrulayıcı aile (yalnız test aşaması): H2 ve H3, 3 harita, 6 test Holm + H3 TOST
    if stage == "test":
        print("\n" + "=" * 120)
        print("DOĞRULAYICI AİLE (ön-kayıtlı, 6 test, Holm): H2 = RR[Rad|TD] vs RR[Rad|Stat] ; H3 = RR[Ger|TD] vs RR[Rad|TD]")
        print("=" * 120)
        keys, ps = [], []
        for name in instances:
            v = conf_store[name]
            keys.append(("H2", name, "RR[Rad|TD]", "RR[Rad|Stat]"))
            ps.append(mwu_p(v["RR[Rad|TD]"], v["RR[Rad|Stat]"]))
            keys.append(("H3", name, "RR[Ger|TD]", "RR[Rad|TD]"))
            ps.append(mwu_p(v["RR[Ger|TD]"], v["RR[Rad|TD]"]))
        adj = holm(ps)
        tost_raw = []
        for name in instances:
            v = conf_store[name]
            tost_raw.append(tost_p(v["RR[Ger|TD]"], v["RR[Rad|TD]"], 0.01))
        tost_adj = holm(tost_raw)
        h3_better, h3_worse = 0, 0
        h2_sig = 0
        for k, (h, name, a_, b_) in enumerate(keys):
            v = conf_store[name]
            est, lo, hi = rel_diff_ci(v[a_], v[b_])
            aa = a12(v[a_], v[b_])
            extra = ""
            if h == "H3":
                ti = instances.index(name)
                extra = f" | TOST(±%1) p={tost_raw[ti]:.2e}, p_Holm={tost_adj[ti]:.2e}"
                if adj[k] < 0.05 and est < 0:
                    h3_better += 1
                if adj[k] < 0.05 and est > 0:
                    h3_worse += 1
            else:
                if adj[k] < 0.05 and est < 0:
                    h2_sig += 1
            print(f"  {h} {name:7s} {a_:12s} vs {b_:12s}: Δ={est:+7.2f}% [{lo:+7.2f}, {hi:+7.2f}] | p={ps[k]:.2e} | "
                  f"p_Holm(6)={adj[k]:.2e} | A12={aa:.2f}{extra}")
            test_rows.append({"stage": stage, "instance": name, "family": "dogrulayici(6)", "test": h,
                              "a": a_, "b": b_, "rel_diff_pct": est, "ci_lo": lo, "ci_hi": hi,
                              "p_raw": ps[k], "p_holm": adj[k], "a12": aa})
        print("-" * 120)
        print(f"H2 (TD-saat ekleme etkisi, radyal yıkım altında): {h2_sig}/3 test haritasında anlamlı iyileşme")
        print(f"H3 (gerilim etkisi, TD ekleme altında): {h3_better}/3 haritada anlamlı iyileşme, {h3_worse}/3 haritada anlamlı kötüleşme")
        if h3_better >= 2 and h3_worse == 0:
            print("ÖN-KAYITLI KARAR KURALI: Gerilim bileşeni katkı sağlıyor -> önerilen yöntem adı 'TG-R&R' (RR[Ger|TD]).")
        else:
            print("ÖN-KAYITLI KARAR KURALI: Gerilim katkısı gösterilemedi -> önerilen yöntem adı 'CA-R&R' (RR[Rad|TD]).")

    raw_csv = os.path.join(SCRIPT_DIR, f"results_{stage}_raw.csv")
    sum_csv = os.path.join(SCRIPT_DIR, f"results_{stage}_summary.csv")
    tst_csv = os.path.join(SCRIPT_DIR, f"results_{stage}_tests.csv")
    for path, rows in [(raw_csv, raw_rows), (sum_csv, sum_rows), (tst_csv, test_rows)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\nToplam geçersiz tur: {total_invalid} | Alt sınırın altında kalan sonuç: {total_below_lb}")
    print(f"Kaydedilen dosyalar: {raw_csv}, {sum_csv}, {tst_csv}")


ALPHA_METHODS = ["ILS-TD", "ILS-Vekil", "RR[Rad|Stat]", "RR[Rad|TD]", "RR[Ger|TD]"]
ALPHA_TESTS = [
    ("B|Rad", "RR[Rad|TD]", "RR[Rad|Stat]"),
    ("vs ILS-Vekil", "RR[Rad|TD]", "ILS-Vekil"),
    ("vs ILS-TD", "RR[Rad|TD]", "ILS-TD"),
    ("Ger|TD", "RR[Ger|TD]", "RR[Rad|TD]"),
]


def run_alpha(runs, workers):
    mmax, dev0 = load_tuned()
    alphas = [0.0, 0.5, 1.0, 2.0]
    print("=" * 120)
    print(f"AŞAMA: ALPHA DUYARLILIĞI | α={alphas} | Haritalar={ALPHA_INSTANCES} | runs={runs}, workers={workers}")
    print("=" * 120)
    warmup_jit()
    seeds = [4000000 + 1000 * (r + 1) for r in range(runs)]
    rows, pend = [], []
    for name in ALPHA_INSTANCES:
        for al in alphas:
            D, P, shift, amp, Tp, cand, rad, lb = prepare_instance(name, al)
            n = D.shape[0]
            budget = time_budget_for_n(n)
            tasks = []
            for r, s in enumerate(seeds):
                for mname in ALPHA_METHODS:
                    mi = METHOD_IDX[mname]
                    tasks.append(((mname, r), (lambda mi=mi, s=s:
                                               run_method(mi, D, shift, amp, Tp, cand, rad, budget, s, mmax, dev0))))
            res = run_tasks(tasks, workers)
            vals = {m: np.array([res[(m, r)][0] for r in range(runs)]) for m in ALPHA_METHODS}
            for m in ALPHA_METHODS:
                for r in range(runs):
                    L, ev, tr = res[(m, r)]
                    if not validate_tour(tr, n, L, D, shift, amp, Tp):
                        print(f"UYARI: geçersiz tur {name} α={al} {m} run={r}")
            for lab, a_, b_ in ALPHA_TESTS:
                est, lo, hi = rel_diff_ci(vals[a_], vals[b_])
                pend.append({"instance": name, "alpha": al, "test": lab, "a": a_, "b": b_,
                             "rel_diff_pct": est, "ci_lo": lo, "ci_hi": hi,
                             "p_raw": mwu_p(vals[a_], vals[b_]), "a12": a12(vals[a_], vals[b_])})
            means = {m: float(((vals[m] / lb) - 1.0).mean() * 100.0) for m in ALPHA_METHODS}
            rows.append({"instance": name, "alpha": al, "lb": lb,
                         **{f"mean_lb_gap_pct[{m}]": means[m] for m in ALPHA_METHODS}})
            print(f"[{name} α={al:3.1f}] " + " | ".join(f"{m}={means[m]:7.2f}%LB" for m in ALPHA_METHODS))
    adj = holm([p["p_raw"] for p in pend])
    for k, p in enumerate(pend):
        p["p_holm_all"] = float(adj[k])
    print("\nGöreli farklar (Δ% = (a-b)/b; negatif = a daha iyi), tüm tablo Holm düzeltmeli (" + str(len(pend)) + " test):")
    for p in pend:
        print(f"  {p['instance']:8s} α={p['alpha']:3.1f} {p['test']:13s} {p['a']:12s} vs {p['b']:12s}: "
              f"Δ={p['rel_diff_pct']:+7.2f}% [{p['ci_lo']:+7.2f}, {p['ci_hi']:+7.2f}] | p={p['p_raw']:.2e} | "
              f"p_Holm={p['p_holm_all']:.2e} | A12={p['a12']:.2f}")
    for path, rr in [(os.path.join(SCRIPT_DIR, "results_alpha_summary.csv"), rows),
                     (os.path.join(SCRIPT_DIR, "results_alpha_tests.csv"), pend)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader()
            w.writerows(rr)
    print("Kaydedildi: results_alpha_summary.csv, results_alpha_tests.csv")


def main():
    parser = argparse.ArgumentParser(description="TD-TSP (IGP) 3x2 R&R deney çerçevesi v2")
    parser.add_argument("--stage", type=str, default="selftest", choices=["selftest", "tune", "dev", "test", "alpha"])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    sys.stdout = Tee(os.path.join(SCRIPT_DIR, f"{args.stage}_output.txt"))
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()
    print(f"Kod Dosyası : {os.path.abspath(__file__)}")
    print(f"SHA-256     : {sha}")
    print(f"İşçi sayısı : {args.workers} (fiziksel çekirdek: 16)")
    if args.stage == "selftest":
        run_selftest()
    elif args.stage == "tune":
        run_tune(args.runs, args.workers)
    elif args.stage == "dev":
        run_benchmark_stage("dev", DEV_INSTANCES, args.runs, args.workers)
    elif args.stage == "test":
        run_benchmark_stage("test", TEST_INSTANCES, args.runs, args.workers)
    elif args.stage == "alpha":
        run_alpha(args.runs, args.workers)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
