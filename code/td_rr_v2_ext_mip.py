# -*- coding: utf-8 -*-
"""
Dış Genel Amaçlı MILP Kıyaslaması (HiGHS Disaggregate Piecewise-Linear IGP MILP)
================================================================================
Journal of Heuristics revizyonu (Adım 1, Madde 2) kapsamında, kendi Numba
uygulamalarımıza (RR, ILS-TD+, ALNS-TD, RDP-MD) ek olarak tamamen bağımsız,
üçüncü parti genel amaçlı bir MILP çözücüsü olan HiGHS (scipy.optimize.milp;
Huangfu & Hall, 2018) ile küçük/orta ölçekli örneklerde doğrudan karşılaştırma
yürütür:
  1) Cordeau vd. (2014) yayımlanmış n=15 (16 düğüm, Z=3) 12 standart örnek
  2) Gerçek yönlü OSM İstanbul Avrupa Yakası yol ağı (Z=16, n in {8, 10, 12})
  3) Faz kaymalı 8-dilimli TSPLIB alt-örnekleri (eil51, berlin52, kroA100, n in {8, 10})

Çıktı: results_supp_external_mip.csv
"""

import glob
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import td_rr_v2 as core
import td_rr_v2_q1_roadnet as rn
import td_rr_v2_std_bench as sb
import td_rr_v2_supp as supp

warnings.filterwarnings("ignore", category=RuntimeWarning)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _igp_arr_cordeau(d_ij, z_ends, spds, t):
    rem = float(d_ij)
    cur = float(t)
    for z in range(len(z_ends)):
        if cur < z_ends[z]:
            v = float(spds[z])
            dt = z_ends[z] - cur
            if rem <= dt * v + 1e-12:
                return cur + rem / v
            rem -= dt * v
            cur = float(z_ends[z])
    return cur + rem / float(spds[-1])


def _osm_arr(d_ij, spds, L, t):
    rem = float(d_ij)
    cur = float(t)
    Z = len(spds)
    for _ in range(400):
        k = int(cur // L)
        b_end = (k + 1) * L
        v = float(spds[k % Z])
        dt = b_end - cur
        if rem <= dt * v + 1e-12:
            return cur + rem / v
        rem -= dt * v
        cur = b_end
    return cur


def _tsplib_arr(u, v, t, D, shift, amp, Tp):
    return float(t) + float(core.edge_travel_time(u, v, float(t), D, shift, amp, Tp))


def build_cordeau_pwl(d_ij, z_ends, spds, T_max):
    Z = len(z_ends)
    z_starts = [0.0] + [float(x) for x in z_ends[:-1]]
    bps = {0.0, float(T_max)}
    for z in range(Z - 1):
        g = float(z_ends[z])
        if 0.0 < g < T_max:
            bps.add(g)
    for m in range(Z - 1):
        rem = float(d_ij)
        cur = float(z_ends[m])
        for z in range(m, -1, -1):
            b0 = z_starts[z]
            v = float(spds[z])
            if cur > b0:
                max_d = (cur - b0) * v
                if rem <= max_d + 1e-12:
                    td = cur - rem / v
                    if 0.0 < td < T_max:
                        bps.add(float(td))
                    rem = 0.0
                    break
                rem -= max_d
                cur = b0
    s = sorted(bps)
    clean = [s[0]]
    for x in s[1:]:
        if x - clean[-1] > 1e-7:
            clean.append(x)
        else:
            clean[-1] = x
    segs = []
    for a, b in zip(clean[:-1], clean[1:]):
        fa = _igp_arr_cordeau(d_ij, z_ends, spds, a)
        fb = _igp_arr_cordeau(d_ij, z_ends, spds, b)
        sl = (fb - fa) / (b - a)
        segs.append((a, b, sl, fa - sl * a))
    return segs


def build_osm_pwl(d_ij, spds, L, T_max):
    Z = len(spds)
    bps = {0.0, float(T_max)}
    n_bins = int(math.ceil(T_max / L)) + 1
    for m in range(1, n_bins):
        tg = m * L
        if 0.0 < tg < T_max:
            bps.add(float(tg))
    max_arr_m = int(math.ceil((T_max + d_ij / max(float(np.min(spds)), 1e-6)) / L)) + 2
    for m in range(1, max_arr_m):
        rem = float(d_ij)
        cur = m * L
        k = m - 1
        while k >= 0 and rem > 1e-12:
            b0 = k * L
            v = float(spds[k % Z])
            max_d = (cur - b0) * v
            if rem <= max_d + 1e-12:
                td = cur - rem / v
                if 0.0 < td < T_max:
                    bps.add(float(td))
                rem = 0.0
                break
            rem -= max_d
            cur = b0
            k -= 1
    s = sorted(bps)
    clean = [s[0]]
    for x in s[1:]:
        if x - clean[-1] > 1e-7:
            clean.append(x)
        else:
            clean[-1] = x
    segs = []
    for a, b in zip(clean[:-1], clean[1:]):
        fa = _osm_arr(d_ij, spds, L, a)
        fb = _osm_arr(d_ij, spds, L, b)
        sl = (fb - fa) / (b - a)
        ic = fa - sl * a
        segs.append((a, b, sl, ic))
    merged = [segs[0]]
    for a, b, sl, ic in segs[1:]:
        pa, pb, psl, pic = merged[-1]
        if abs(sl - psl) < 1e-6 and abs(ic - pic) < 1e-4:
            merged[-1] = (pa, b, psl, pic)
        else:
            merged.append((a, b, sl, ic))
    return merged


def build_tsplib_pwl(u, v, D, shift, amp, Tp, T_max):
    Z = 8
    Lz = Tp / float(Z)
    sh = 0.5 * (float(shift[u]) + float(shift[v])) * Z
    am = 0.5 * (float(amp[u]) + float(amp[v]))
    levels = core.LEVELS

    def v_at_bin(k):
        return 1.0 / (1.0 + am * float(levels[k % Z]))

    def bin_end_time(k):
        return (k + 1.0 - sh) * Lz

    def bin_start_time(k):
        return (k - sh) * Lz

    bps = {0.0, float(T_max)}
    k_lo = int(math.floor(0.0 / Lz + sh)) - 1
    k_hi = int(math.ceil((T_max + float(D[u, v]) * (1.0 + am)) / Lz + sh)) + 2
    for k in range(k_lo, k_hi + 1):
        tg = bin_end_time(k)
        if 0.0 < tg < T_max:
            bps.add(float(tg))
    # Backward integrate from each bin end time in (0, max_arr]
    for m in range(k_lo, k_hi + 1):
        target = bin_end_time(m)
        if target <= 0.0:
            continue
        rem = float(D[u, v])
        cur = target
        k = m
        while cur > 0.0 and rem > 1e-12:
            b0 = max(0.0, bin_start_time(k))
            vv = v_at_bin(k)
            max_d = (cur - b0) * vv
            if rem <= max_d + 1e-12:
                td = cur - rem / vv
                if 0.0 < td < T_max:
                    bps.add(float(td))
                rem = 0.0
                break
            rem -= max_d
            cur = b0
            k -= 1
            if k < k_lo - 20:
                break

    s = sorted(bps)
    clean = [s[0]]
    for x in s[1:]:
        if x - clean[-1] > 1e-7:
            clean.append(x)
        else:
            clean[-1] = x
    segs = []
    for a, b in zip(clean[:-1], clean[1:]):
        fa = _tsplib_arr(u, v, a, D, shift, amp, Tp)
        fb = _tsplib_arr(u, v, b, D, shift, amp, Tp)
        sl = (fb - fa) / (b - a)
        segs.append((a, b, sl, fa - sl * a))
    return segs


def solve_disaggregate_pwl_milp(n, segs_dict, arrival_at_0_dict, UB_horizon, t_serv=0.0, time_limit=25.0):
    arcs = []
    arc_map = {}
    tot_y = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if i == 0:
                segs = [(0.0, 0.0, 0.0, float(arrival_at_0_dict[(0, j)]))]
            else:
                segs = segs_dict[(i, j)]
            arc_map[(i, j)] = (tot_y, segs)
            tot_y += len(segs)
            arcs.append((i, j, segs))

    off_t = tot_y
    off_w = 2 * tot_y
    off_u = off_w + n
    N_var = off_u + n

    c = np.zeros(N_var, dtype=np.float64)
    c[off_w + 0] = 1.0
    integ = np.zeros(N_var, dtype=int)
    integ[:tot_y] = 1

    lb = np.zeros(N_var, dtype=np.float64)
    ub = np.full(N_var, np.inf, dtype=np.float64)
    ub[:tot_y] = 1.0
    for i, j, segs in arcs:
        y0, _ = arc_map[(i, j)]
        for s, (a, b, sl, ic) in enumerate(segs):
            ub[off_t + y0 + s] = b
    ub[off_w:off_u] = float(UB_horizon)
    lb[off_u + 0] = 0.0
    ub[off_u + 0] = 0.0
    lb[off_u + 1:] = 1.0
    ub[off_u + 1:] = float(n - 1)

    ri, ci, vi, lo, hi = [], [], [], [], []
    r = 0

    def add(terms, l_val, u_val):
        nonlocal r
        for col, val in terms:
            ri.append(r)
            ci.append(col)
            vi.append(val)
        lo.append(l_val)
        hi.append(u_val)
        r += 1

    for i in range(n):
        add([(arc_map[(i, j)][0] + s, 1.0) for j in range(n) if j != i for s in range(len(arc_map[(i, j)][1]))], 1.0, 1.0)
        add([(arc_map[(k, i)][0] + s, 1.0) for k in range(n) if k != i for s in range(len(arc_map[(k, i)][1]))], 1.0, 1.0)

    for i, j, segs in arcs:
        y0, _ = arc_map[(i, j)]
        for s, (a, b, sl, ic) in enumerate(segs):
            if a != 0.0:
                add([(off_t + y0 + s, 1.0), (y0 + s, -a)], 0.0, np.inf)
            add([(off_t + y0 + s, 1.0), (y0 + s, -b)], -np.inf, 0.0)

    for i in range(1, n):
        terms = [(off_w + i, -1.0)]
        for j in range(n):
            if j == i:
                continue
            y0, segs = arc_map[(i, j)]
            for s in range(len(segs)):
                terms.append((off_t + y0 + s, 1.0))
                if t_serv != 0.0:
                    terms.append((y0 + s, -t_serv))
        add(terms, 0.0, 0.0)

    for j in range(n):
        terms = [(off_w + j, -1.0)]
        for i in range(n):
            if i == j:
                continue
            y0, segs = arc_map[(i, j)]
            for s, (a, b, sl, ic) in enumerate(segs):
                if abs(sl) > 1e-12:
                    terms.append((off_t + y0 + s, sl))
                terms.append((y0 + s, ic))
        add(terms, 0.0, 0.0)

    for i in range(1, n):
        for j in range(1, n):
            if i == j:
                continue
            y0, segs = arc_map[(i, j)]
            add([(off_u + i, 1.0), (off_u + j, -1.0)] + [(y0 + s, float(n - 1)) for s in range(len(segs))], -np.inf, float(n - 2))

    A = lil_matrix((r, N_var), dtype=np.float64)
    A[ri, ci] = vi

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integ,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A.tocsc(), lo, hi),
        options={"time_limit": float(time_limit), "mip_rel_gap": 1e-6},
    )
    elapsed = time.perf_counter() - t0

    sub = (n - 1) * t_serv
    obj_raw = float(res.fun) if res.fun is not None else np.nan
    dual_raw = getattr(res, "mip_dual_bound", None)
    dual_raw = float(dual_raw) if dual_raw is not None else np.nan

    tour = None
    if res.x is not None and not np.isnan(obj_raw):
        nxt = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                y0, segs = arc_map[(i, j)]
                if sum(res.x[y0 + s] for s in range(len(segs))) > 0.5:
                    nxt[i] = j
                    break
        if len(nxt) == n:
            tr = [0]
            cur = 0
            for _ in range(n - 1):
                cur = nxt.get(cur, -1)
                if cur < 0:
                    break
                tr.append(cur)
            if len(tr) == n and len(set(tr)) == n and nxt.get(tr[-1], -1) == 0:
                tour = np.array(tr, dtype=np.int64)

    obj = obj_raw - sub if not np.isnan(obj_raw) else np.nan
    dual = dual_raw - sub if not np.isnan(dual_raw) else np.nan
    return {
        "n_binaries": tot_y,
        "milp_obj": obj,
        "milp_dual": dual,
        "milp_time_s": elapsed,
        "milp_status": int(res.status),
        "tour": tour,
    }


def main():
    rows = []

    # 1) Warmup Numba engines (using full D_w so candidate indices are valid!)
    D_w, _, sh_w, am_w, Tp_w, cl_w, rl_w, _ = core.prepare_instance("eil51", alpha=1.0)
    core.solve_rr(D_w, sh_w, am_w, Tp_w, cl_w, rl_w, 0.02, 1, 8, 0.04, core.RUIN_RADIAL, False)
    core.solve_rr(D_w, sh_w, am_w, Tp_w, cl_w, rl_w, 0.02, 1, 8, 0.04, core.RUIN_RADIAL, True)
    supp.run_rdp_md(D_w, sh_w, am_w, Tp_w, cl_w, 0.02, 1)
    supp.run_ils_td_plus(D_w, sh_w, am_w, Tp_w, cl_w, 0.02, 1)

    # ------------------------------------------------------------------
    # SUITE 1: Cordeau et al. (2014) n=15 (12 published instances, Z=3)
    # ------------------------------------------------------------------
    cordeau_files = sorted(glob.glob(os.path.join(BASE_DIR, "instances", "standard_benchmarks", "cordeau_2014", "15_*.json")))
    print(f"[SUITE 1] Cordeau et al. (2014) n=15 ({len(cordeau_files)} ornek), HiGHS 25s limit...")
    # Numba warmup on first Cordeau instance
    D0, C0, ze0, cs0, vm0, ca0, ra0, n0 = sb.load_published_json(cordeau_files[0])
    sb.igp_held_karp_exact(D0, C0, ze0, cs0)
    sb.igp_run_rdp_md(D0, C0, ze0, cs0, ca0, 0.05, 1)
    sb.igp_run_ils_td_plus(D0, C0, ze0, cs0, ca0, 0.05, 1)
    sb.igp_solve_rr(D0, C0, ze0, cs0, vm0, ca0, ra0, 0.05, 1, 8, 0.04, 1, False)
    sb.igp_solve_rr(D0, C0, ze0, cs0, vm0, ca0, ra0, 0.05, 1, 8, 0.04, 1, True)

    for idx_f, fp in enumerate(cordeau_files):
        inst = os.path.basename(fp).replace(".json", "")
        D, C, z_ends, cspeeds, v_max, cand, rad, n = sb.load_published_json(fp)
        opt_hk = float(sb.igp_held_karp_exact(D, C, z_ends, cspeeds))
        nn_tour = sb.igp_td_nn_tour(D, C, z_ends, cspeeds)
        nn_td = float(sb.igp_tour_cost(nn_tour, D, C, z_ends, cspeeds))

        segs_dict = {}
        arr0_dict = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                sp = cspeeds[C[i, j]]
                if i == 0:
                    arr0_dict[(0, j)] = _igp_arr_cordeau(D[0, j], z_ends, sp, 0.0)
                else:
                    segs_dict[(i, j)] = build_cordeau_pwl(D[i, j], z_ends, sp, float(z_ends[-1]))

        mres = solve_disaggregate_pwl_milp(n, segs_dict, arr0_dict, float(z_ends[-1]), t_serv=0.0, time_limit=25.0)
        if mres["tour"] is not None:
            chk = float(sb.igp_tour_cost(mres["tour"], D, C, z_ends, cspeeds))
            assert abs(chk - mres["milp_obj"]) < 1e-4, f"Mismatch on {inst}: {chk} vs {mres['milp_obj']}"

        # Run R&R + external heuristics (10 seeds @ 0.15s)
        rdp_c, ils_c, st_c, td_c = [], [], [], []
        for s in range(10):
            sd = 910000 + idx_f * 100 + s
            rc, _, _ = sb.igp_run_rdp_md(D, C, z_ends, cspeeds, cand, 0.15, sd)
            ic, _, _, _ = sb.igp_run_ils_td_plus(D, C, z_ends, cspeeds, cand, 0.15, sd)
            sc, _, _ = sb.igp_solve_rr(D, C, z_ends, cspeeds, v_max, cand, rad, 0.15, sd, 12, 0.04, 1, False)
            tc, _, _ = sb.igp_solve_rr(D, C, z_ends, cspeeds, v_max, cand, rad, 0.15, sd, 12, 0.04, 1, True)
            rdp_c.append(rc)
            ils_c.append(ic)
            st_c.append(sc)
            td_c.append(tc)

        mo = mres["milp_obj"]
        md = mres["milp_dual"]
        sgap = ((mo - md) / mo * 100.0) if (not np.isnan(mo) and not np.isnan(md) and mo > 0) else np.nan
        ogap = ((mo - opt_hk) / opt_hk * 100.0) if not np.isnan(mo) else np.nan
        row = {
            "suite": "cordeau_2014",
            "instance": inst,
            "n_nodes": n,
            "z_bins": len(z_ends),
            "t_serv_s": 0.0,
            "n_binaries": mres["n_binaries"],
            "opt_hk": opt_hk,
            "milp_obj": mo,
            "milp_dual": md,
            "milp_solver_gap_pct": sgap,
            "milp_opt_gap_pct": ogap,
            "milp_time_s": mres["milp_time_s"],
            "milp_status": mres["milp_status"],
            "nn_td": nn_td,
            "rdp_mean": float(np.mean(rdp_c)),
            "ils_plus_mean": float(np.mean(ils_c)),
            "rr_stat_mean": float(np.mean(st_c)),
            "rr_td_mean": float(np.mean(td_c)),
            "rr_td_opt_gap_pct": (float(np.mean(td_c)) - opt_hk) / opt_hk * 100.0,
        }
        rows.append(row)
        print(f"  {inst}: HK={opt_hk:.2f} | MILP({mres['milp_time_s']:.2f}s) obj={mo:.2f} dual={md:.2f} sgap={sgap:.2f}% | Stat={np.mean(st_c):.2f} TD={np.mean(td_c):.2f}")

    # ------------------------------------------------------------------
    # SUITE 2: Directed OSM Istanbul European Road Graph
    # ------------------------------------------------------------------
    print("\n[SUITE 2] Directed OSM Istanbul Road Graph (n=8, 10, 12), HiGHS 25s limit...")
    osm = rn.load_istanbul_osm_roadnet()
    ibb = rn.load_ibb_two_months()
    mp = rn.precompute_osm_road_mapping(osm, ibb)
    core_mask = (
        (ibb["sensor_lon"] >= 28.65)
        & (ibb["sensor_lon"] < 28.995)
        & (ibb["sensor_lat"] >= 40.96)
        & (ibb["sensor_lat"] <= 41.14)
    )
    V_async = ibb["V_weekday_mean"]
    for nn, ts, iname in [(8, 0.0, "ist_osm8_ts0"), (10, 0.0, "ist_osm10_ts0"), (12, 0.0, "ist_osm12_ts0"), (10, 900.0, "ist_osm10_ts900")]:
        sel = rn.select_sensor_subset(ibb, mp, nn, region_mask=core_mask, min_sep_m=250.0)
        D_r, ps, pl = rn.extract_shortest_paths_edge_lists(mp, mp["sens_osm_node"][sel])
        V_p, T_s = rn.build_path_speed_tensor(D_r, ps, pl, V_async)
        cl, rl = rn.osm_build_cand_lists(T_s, min(28, nn - 1), min(60, nn - 1))
        opt_hk = float(rn.osm_held_karp_exact(D_r, V_p, 3600.0, ts))

        # Greedy NN for tight safe UB_tot
        vis = [False] * nn
        vis[0] = True
        u = 0
        tt_nn = 0.0
        for _ in range(nn - 1):
            bv = -1
            ba = 1e18
            for vv in range(1, nn):
                if not vis[vv]:
                    ar = tt_nn + float(rn.osm_edge_tt(u, vv, tt_nn, D_r, V_p, 3600.0))
                    if ar < ba:
                        ba = ar
                        bv = vv
            vis[bv] = True
            tt_nn = ba + ts
            u = bv
        tt_nn += float(rn.osm_edge_tt(u, 0, tt_nn, D_r, V_p, 3600.0))
        UB_hor = tt_nn + 10.0
        nn_drv = tt_nn - (nn - 1) * ts

        segs_dict = {}
        arr0_dict = {}
        for i in range(nn):
            for j in range(nn):
                if i == j:
                    continue
                if i == 0:
                    arr0_dict[(0, j)] = _osm_arr(D_r[0, j], V_p[0, j], 3600.0, 0.0)
                else:
                    segs_dict[(i, j)] = build_osm_pwl(D_r[i, j], V_p[i, j], 3600.0, UB_hor)

        mres = solve_disaggregate_pwl_milp(nn, segs_dict, arr0_dict, UB_hor, t_serv=ts, time_limit=25.0)
        if mres["tour"] is not None:
            chk = float(rn.osm_tour_drive_time(mres["tour"], D_r, V_p, 3600.0, ts))
            assert abs(chk - mres["milp_obj"]) < 1e-2, f"OSM mismatch on {iname}: {chk} vs {mres['milp_obj']}"

        rdp_c, ils_c, st_c, td_c = [], [], [], []
        for s in range(10):
            sd = 920000 + nn * 100 + s
            rdp_c.append(float(rn.osm_run_rdp_md(D_r, V_p, 3600.0, ts, cl, sd)))
            ils_c.append(float(rn.osm_run_ils_td_plus(D_r, V_p, 3600.0, ts, cl, sd, core.now() + 0.25)[0]))
            st_c.append(float(rn.osm_solve_rr(D_r, V_p, T_s, 3600.0, ts, cl, rl, 1, 0, min(20, nn - 3), 0.04, sd, 0.25, core.now() + 0.25)[0]))
            td_c.append(float(rn.osm_solve_rr(D_r, V_p, T_s, 3600.0, ts, cl, rl, 1, 1, min(20, nn - 3), 0.04, sd, 0.25, core.now() + 0.25)[0]))

        mo = mres["milp_obj"]
        md = mres["milp_dual"]
        sgap = ((mo - md) / mo * 100.0) if (not np.isnan(mo) and not np.isnan(md) and mo > 0) else np.nan
        ogap = ((mo - opt_hk) / opt_hk * 100.0) if not np.isnan(mo) else np.nan
        rows.append({
            "suite": "osm_istanbul",
            "instance": iname,
            "n_nodes": nn,
            "z_bins": 16,
            "t_serv_s": ts,
            "n_binaries": mres["n_binaries"],
            "opt_hk": opt_hk,
            "milp_obj": mo,
            "milp_dual": md,
            "milp_solver_gap_pct": sgap,
            "milp_opt_gap_pct": ogap,
            "milp_time_s": mres["milp_time_s"],
            "milp_status": mres["milp_status"],
            "nn_td": nn_drv,
            "rdp_mean": float(np.mean(rdp_c)),
            "ils_plus_mean": float(np.mean(ils_c)),
            "rr_stat_mean": float(np.mean(st_c)),
            "rr_td_mean": float(np.mean(td_c)),
            "rr_td_opt_gap_pct": (float(np.mean(td_c)) - opt_hk) / opt_hk * 100.0,
        })
        print(f"  {iname}: ny={mres['n_binaries']} HK={opt_hk:.2f} | MILP({mres['milp_time_s']:.2f}s) obj={mo:.2f} dual={md:.2f} sgap={sgap:.2f}% | Stat={np.mean(st_c):.2f} TD={np.mean(td_c):.2f}")

    # ------------------------------------------------------------------
    # SUITE 3: Phase-Shifted TSPLIB Z=8 (eil51_n8, berlin52_n8, kroA100_n8, eil51_n10)
    # ------------------------------------------------------------------
    print("\n[SUITE 3] Phase-Shifted 8-Zone TSPLIB (n=8, 10), HiGHS 20s limit...")
    for idx_m, (mname, nn) in enumerate([("eil51", 8), ("berlin52", 8), ("kroA100", 8), ("eil51", 10)]):
        D_f, P_f, sh_f, am_f, _, _, _, _ = core.prepare_instance(mname, alpha=1.0)
        D = D_f[:nn, :nn].copy()
        sh = sh_f[:nn].copy()
        am = am_f[:nn].copy()
        nn_dists = []
        for u_i in range(nn):
            mn = 1e18
            for v_j in range(nn):
                if u_i != v_j and D[u_i, v_j] < mn:
                    mn = D[u_i, v_j]
            nn_dists.append(mn)
        Tp = float(nn * np.mean(nn_dists))
        opt_hk_val, _ = supp.held_karp_td_exact(D, sh, am, Tp)
        opt_hk = float(opt_hk_val)
        # Deterministic greedy TD-NN (matching Suites 1 & 2, independent of prior RNG state)
        vis_ts = [False] * nn
        vis_ts[0] = True
        u_ts = 0
        tt_ts = 0.0
        for _ in range(nn - 1):
            bv_ts = -1
            ba_ts = 1e18
            for vv_ts in range(1, nn):
                if not vis_ts[vv_ts]:
                    ar_ts = tt_ts + float(core.edge_travel_time(u_ts, vv_ts, tt_ts, D, sh, am, Tp))
                    if ar_ts < ba_ts:
                        ba_ts = ar_ts
                        bv_ts = vv_ts
            vis_ts[bv_ts] = True
            tt_ts = ba_ts
            u_ts = bv_ts
        tt_ts += float(core.edge_travel_time(u_ts, 0, tt_ts, D, sh, am, Tp))
        nn_td = float(tt_ts)
        UB_hor = nn_td * 1.02

        segs_dict = {}
        arr0_dict = {}
        for i in range(nn):
            for j in range(nn):
                if i == j:
                    continue
                if i == 0:
                    arr0_dict[(0, j)] = _tsplib_arr(0, j, 0.0, D, sh, am, Tp)
                else:
                    segs_dict[(i, j)] = build_tsplib_pwl(i, j, D, sh, am, Tp, UB_hor)

        # Spot-check PWL accuracy vs core.edge_travel_time on arc (1, 2)
        test_ts = np.linspace(0.0, UB_hor * 0.99, 25)
        for tt in test_ts:
            exact_a = _tsplib_arr(1, 2, tt, D, sh, am, Tp)
            pwl_a = None
            for a, b, sl, ic in segs_dict[(1, 2)]:
                if a - 1e-7 <= tt <= b + 1e-7:
                    pwl_a = sl * tt + ic
                    break
            assert pwl_a is not None and abs(exact_a - pwl_a) < 1e-4, f"PWL mismatch {mname} n={nn} t={tt}: {exact_a} vs {pwl_a}"

        mres = solve_disaggregate_pwl_milp(nn, segs_dict, arr0_dict, UB_hor, t_serv=0.0, time_limit=20.0)
        if mres["tour"] is not None:
            chk = float(core.td_tour_cost(mres["tour"], D, sh, am, Tp))
            assert abs(chk - mres["milp_obj"]) < 1e-3, f"TSPLIB mismatch on {mname}_n{nn}: {chk} vs {mres['milp_obj']}"

        cl = core.build_cand_list(D, min(20, nn - 1))
        rl = cl.copy()
        rdp_c, ils_c, st_c, td_c = [], [], [], []
        for s in range(10):
            sd = 930000 + idx_m * 1000 + nn * 100 + s
            rdp_c.append(float(supp.run_rdp_md(D, sh, am, Tp, cl, 0.20, sd)[0]))
            ils_c.append(float(supp.run_ils_td_plus(D, sh, am, Tp, cl, 0.20, sd)[0]))
            st_c.append(float(core.solve_rr(D, sh, am, Tp, cl, rl, 0.20, sd, min(6, nn - 3), 0.04, core.RUIN_RADIAL, False)[0]))
            td_c.append(float(core.solve_rr(D, sh, am, Tp, cl, rl, 0.20, sd, min(6, nn - 3), 0.04, core.RUIN_RADIAL, True)[0]))

        mo = mres["milp_obj"]
        md = mres["milp_dual"]
        sgap = ((mo - md) / mo * 100.0) if (not np.isnan(mo) and not np.isnan(md) and mo > 0) else np.nan
        ogap = ((mo - opt_hk) / opt_hk * 100.0) if not np.isnan(mo) else np.nan
        rows.append({
            "suite": "tsplib_8zone",
            "instance": f"{mname}_n{nn}",
            "n_nodes": nn,
            "z_bins": 8,
            "t_serv_s": 0.0,
            "n_binaries": mres["n_binaries"],
            "opt_hk": opt_hk,
            "milp_obj": mo,
            "milp_dual": md,
            "milp_solver_gap_pct": sgap,
            "milp_opt_gap_pct": ogap,
            "milp_time_s": mres["milp_time_s"],
            "milp_status": mres["milp_status"],
            "nn_td": nn_td,
            "rdp_mean": float(np.mean(rdp_c)),
            "ils_plus_mean": float(np.mean(ils_c)),
            "rr_stat_mean": float(np.mean(st_c)),
            "rr_td_mean": float(np.mean(td_c)),
            "rr_td_opt_gap_pct": (float(np.mean(td_c)) - opt_hk) / opt_hk * 100.0,
        })
        print(f"  {mname}_n{nn}: ny={mres['n_binaries']} HK={opt_hk:.2f} | MILP({mres['milp_time_s']:.2f}s) obj={mo:.2f} dual={md:.2f} sgap={sgap:.2f}% | Stat={np.mean(st_c):.2f} TD={np.mean(td_c):.2f}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(BASE_DIR, "results_supp_external_mip.csv")
    df.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"\n[TAMAM] {len(df)} ornek kaydedildi -> {out_csv}")


if __name__ == "__main__":
    main()
