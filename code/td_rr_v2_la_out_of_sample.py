#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD-TSP v2 — Pre-Registered Out-of-Sample Validation Runner on Directed OSM Los Angeles (METR-LA)
================================================================================================
Pre-committed script for OSF Preregistration (`PREREGISTRATION_LA_out_of_sample.md`).
MUST NOT be executed on the Los Angeles OSM road graph until AFTER the OSF preregistration
is approved and timestamped. Use `--verify-syntax-only` prior to OSF upload to verify imports,
environment specifications, and full 64-character SHA-256 digests without touching LA OSM data.

Methodological Design (Locked Before Observing Any LA Road-Network Data):
  1. Primary Predictor Only in Decision Rule:
       Theta_glob = Psi_global * kappa_edge, frozen threshold Theta*_glob = 0.50,
       frozen OLS line: Delta_hat_pct = +0.4875 - 2.9684 * Theta_glob (zero refitting).
       Theta_loc = Psi_local * kappa_edge (Theta*_loc = 0.074) is logged strictly as a
       descriptive secondary diagnostic and never enters pass/fail decisions.
  2. Strict Separation of Research Questions:
       - Suite LA-A (Primary Real Out-of-Sample Test): Unscaled empirical METR-LA speeds
         (gamma=1.0, lambda=1.0) across la_osm20, la_osm60, la_osm120, la_osm200 under both
         LA_Async and LA_Sync_Control (30 runs per cell; exact Held-Karp OPT_HK at n=20).
       - Suite LA-B (Secondary Artificial Stress Surface): 3x3 = 9 cells (lambda in {0.0, 0.5, 1.0}
         x gamma in {1.0, 2.0, 3.0}) on la_osm200 with t_serv = 0 s and 8.0 s budget (15 runs).
         Evaluated strictly on its 9 homogeneous cells (never pooled with LA-A's t_serv=60 s cell).
  3. Highway Loop Detector Assignment Cutoff (d_max = 1000.0 m + Road-Class Filter):
       METR-LA speeds in metr_la_sensors_24h.csv (PeMS mph, converted to km/h via 1.609344) come
       from 207 freeway loop detectors. A directed OSM arc receives its nearest detector's 16-hour
       speed profile IF AND ONLY IF:
         (a) the arc belongs to a highway/arterial corridor class (motorway, motorway_link,
             trunk, trunk_link, primary, primary_link, secondary, secondary_link), AND
         (b) its midpoint planar distance to the nearest METR-LA detector is <= 1000.0 m
             (with arterial/ramp hourly speeds capped above at 1.15 * freeflow_speed).
       All local/residential/service streets (tertiary, tertiary_link, unclassified, residential,
       living_street, service) AND all arcs with nearest-detector distance > 1000.0 m retain their
       time-invariant OSM road-class free-flow speed across all 16 daytime hours (06:00-22:00).
"""

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import scipy
from numba import njit
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import td_rr_v2 as core
import td_rr_v2_q1_experiments as q1_exp
import td_rr_v2_q1_roadnet as road

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "instances" / "real_traffic"
METR_CSV = REAL_DIR / "metr_la_sensors_24h.csv"
DEFAULT_LA_OSM_ZIP = REAL_DIR / "socal-latest-free.shp.zip"
LA_OSM_CACHE = REAL_DIR / "los_angeles_osm_graph.npz"

# Bounding box: METR-LA detectors (lat [34.0430, 34.2216], lon [-118.5368, -118.1829]) + 0.03 deg margin
LA_LAT_MIN = 34.013
LA_LAT_MAX = 34.252
LA_LON_MIN = -118.567
LA_LON_MAX = -118.153
LA_REF_LAT = 34.130
LA_REF_LON = -118.360

MPH_TO_KMH = 1.609344
D_MAX_SNAP_M = 1000.0
DETECTOR_NODE_CORRIDOR_SNAP_M = 300.0
L_SLICE_S = 3600.0

# Frozen Phase-2 OLS coefficients, LOOCV RMSE, and indeterminate boundary band (zero post-hoc refitting)
FROZEN_THETA_GLOB_STAR = 0.50
FROZEN_THETA_GLOB_RERUN_STAR = 0.565
THETA_INDET_BAND_LOW = 0.45
THETA_INDET_BAND_HIGH = 0.57
FROZEN_OLS_GLOB_B0 = 0.4875
FROZEN_OLS_GLOB_B1 = -2.9684
FROZEN_LOOCV_RMSE_GLOB_PCT = 1.7620

FROZEN_THETA_LOC_STAR = 0.074
FROZEN_OLS_LOC_B0 = 0.1104
FROZEN_OLS_LOC_B1 = -15.0168

# Road classes & free-flow defaults (km/h)
CORRIDOR_TYPES = {
    "motorway": 100.0,
    "motorway_link": 60.0,
    "trunk": 80.0,
    "trunk_link": 50.0,
    "primary": 55.0,
    "primary_link": 40.0,
    "secondary": 45.0,
    "secondary_link": 35.0,
}

LOCAL_TYPES = {
    "tertiary": 35.0,
    "tertiary_link": 30.0,
    "unclassified": 28.0,
    "residential": 25.0,
    "living_street": 18.0,
    "service": 20.0,
}

ALL_DRIVABLE_KMH = {**CORRIDOR_TYPES, **LOCAL_TYPES}
HIGHWAY_SNAP_TYPES = {"motorway", "motorway_link", "trunk", "trunk_link", "primary"}
FREEWAY_MAINLINE_TYPES = {"motorway", "trunk"}
ONEWAY_IMPLICIT = {"motorway", "motorway_link", "trunk_link"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def print_environment_and_hashes():
    files_to_hash = [
        "td_rr_v2.py",
        "PREREGISTRATION_v2_frozen.md",
        "td_rr_v2_supp.py",
        "td_rr_v2_std_bench.py",
        "td_rr_v2_real_and_alns.py",
        "td_rr_v2_q1_roadnet.py",
        "td_rr_v2_q1_experiments.py",
        "td_rr_v2_ext_mip.py",
        "td_rr_v2_la_out_of_sample.py",
        "tuned_params.json",
        "instances/real_traffic/metr_la_sensors_24h.csv",
    ]
    info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "numba_version": numba.__version__,
        "sha256": {},
    }
    for rel in files_to_hash:
        p = BASE_DIR / rel
        if p.exists():
            info["sha256"][rel] = sha256_file(p)
    if DEFAULT_LA_OSM_ZIP.exists():
        st = DEFAULT_LA_OSM_ZIP.stat()
        info["la_osm_archive_provenance"] = {
            "path": "instances/real_traffic/socal-latest-free.shp.zip",
            "size_bytes": int(st.st_size),
            "downloaded_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
            "sha256": sha256_file(DEFAULT_LA_OSM_ZIP),
        }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def load_metr_la_daytime_kmh():
    """
    Loads METR-LA N=207 PeMS highway loop detectors from metr_la_sensors_24h.csv,
    extracting daytime hours 06:00-22:00 (v_06..v_21, Z=16) and converting PeMS
    speeds from mph to km/h (1 mph = 1.609344 km/h).
    """
    if not METR_CSV.exists():
        raise FileNotFoundError(f"Missing frozen METR-LA file: {METR_CSV}")
    df = pd.read_csv(METR_CSV)
    v_cols = [f"v_{h:02d}" for h in range(6, 22)]
    V_mph = df[v_cols].values.astype(np.float64)
    V_kmh = np.clip(V_mph * MPH_TO_KMH, 4.0, 130.0)
    return {
        "sensor_ids": df["sensor_id"].astype(str).values,
        "sensor_lat": df["lat"].values.astype(np.float64),
        "sensor_lon": df["lon"].values.astype(np.float64),
        "V_daytime_kmh": V_kmh,
    }


def load_la_osm_roadnet(osm_zip_path: Path):
    """
    Extracts the largest directed Strongly Connected Component (SCC) of the Los Angeles
    OpenStreetMap road network within [LA_LAT_MIN, LA_LAT_MAX] x [LA_LON_MIN, LA_LON_MAX].
    Supports both Geofabrik ('gis_osm_roads_free_1.shp/.dbf') and BBBike ('*/roads.shp/.dbf').
    """
    if LA_OSM_CACHE.exists():
        d = np.load(LA_OSM_CACHE)
        return {k: d[k] for k in d.files}

    if not osm_zip_path.exists():
        raise FileNotFoundError(
            f"LA OSM shapefile archive not found at {osm_zip_path}. "
            "Download Geofabrik Southern California (socal-latest-free.shp.zip) AFTER OSF registration."
        )

    t0 = time.time()
    print(f"[LA-OSM] Parsing directed Los Angeles road graph from {osm_zip_path} ...")
    with zipfile.ZipFile(osm_zip_path) as z:
        names = z.namelist()
        shp_name, dbf_name = None, None
        for nm in names:
            low = nm.lower()
            if low.endswith("gis_osm_roads_free_1.shp") or low.endswith("/roads.shp") or low == "roads.shp":
                shp_name = nm
                dbf_name = nm[:-4] + ".dbf"
                break
        if shp_name is None or dbf_name not in names:
            raise RuntimeError(f"Could not locate roads .shp/.dbf inside {osm_zip_path}")
        dbf = z.read(dbf_name)
        shp = z.read(shp_name)

    num_rec, hdr_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields = []
    pos = 32
    while dbf[pos] != 0x0D:
        fname = dbf[pos : pos + 11].split(b"\x00")[0].decode("ascii", errors="ignore")
        flen = dbf[pos + 16]
        fields.append((fname, flen))
        pos += 32

    f_off = {}
    c = 1
    for fname, flen in fields:
        f_off[fname.lower()] = (c, c + flen)
        c += flen

    type_key = "fclass" if "fclass" in f_off else "type"
    t0_o, t1_o = f_off[type_key]
    o0_o, o1_o = f_off["oneway"]
    m0_o, m1_o = f_off["maxspeed"]

    rec_types = []
    rec_oneway = []  # 'B' both, 'F' forward, 'T' reverse
    rec_maxspd = []
    off = hdr_len
    for _ in range(num_rec):
        rec = dbf[off : off + rec_len]
        off += rec_len
        if rec[0] == 0x2A:
            rec_types.append("")
            rec_oneway.append("B")
            rec_maxspd.append(0)
            continue
        rtype = rec[t0_o:t1_o].decode("utf-8", errors="ignore").strip()
        ow_raw = rec[o0_o:o1_o].decode("ascii", errors="ignore").strip().upper()
        if ow_raw in ("F", "1", "YES", "TRUE"):
            ow_mode = "F"
        elif ow_raw in ("T", "-1"):
            ow_mode = "T"
        else:
            ow_mode = "B"
        ms_raw = rec[m0_o:m1_o].strip()
        try:
            ms = int(ms_raw) if ms_raw else 0
        except ValueError:
            ms = 0
        rec_types.append(rtype)
        rec_oneway.append(ow_mode)
        rec_maxspd.append(ms)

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

    # Encode road class traits:
    # class_tier: 2 = freeway mainline (motorway/trunk, uncapped detector speed),
    #             1 = ramp/arterial corridor (detector speed if <=1000m, capped at 1.15*ff),
    #             0 = local/residential/service (always static free-flow speed)
    edge_u = []
    edge_v = []
    edge_len = []
    edge_ff_s = []
    edge_ff_mps = []
    edge_tier = []
    edge_hwy_snap = []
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
        if rtype in ALL_DRIVABLE_KMH and content_bytes >= 44:
            shape_type = struct.unpack("<I", shp[shp_off : shp_off + 4])[0]
            if shape_type == 3:
                xmin, ymin, xmax, ymax, n_parts, n_pts = struct.unpack(
                    "<ddddII", shp[shp_off + 4 : shp_off + 44]
                )
                if xmax >= LA_LON_MIN and xmin <= LA_LON_MAX and ymax >= LA_LAT_MIN and ymin <= LA_LAT_MAX:
                    parts = struct.unpack(f"<{n_parts}I", shp[shp_off + 44 : shp_off + 44 + 4 * n_parts])
                    pts_off = shp_off + 44 + 4 * n_parts
                    pts = struct.unpack(f"<{2 * n_pts}d", shp[pts_off : pts_off + 16 * n_pts])
                    ow_mode = rec_oneway[rec_idx]
                    if ow_mode == "B" and rtype in ONEWAY_IMPLICIT:
                        ow_mode = "F"
                    ff_kmh = ALL_DRIVABLE_KMH[rtype]
                    ms = rec_maxspd[rec_idx]
                    if 15 <= ms <= 130:
                        ff_kmh = 0.5 * ff_kmh + 0.5 * float(ms)
                    ff_mps = ff_kmh / 3.6

                    if rtype in FREEWAY_MAINLINE_TYPES:
                        tier = 2
                    elif rtype in CORRIDOR_TYPES:
                        tier = 1
                    else:
                        tier = 0
                    is_hwy_snap = 1 if rtype in HIGHWAY_SNAP_TYPES else 0

                    for p_i in range(n_parts):
                        p_start = parts[p_i]
                        p_end = parts[p_i + 1] if p_i + 1 < n_parts else n_pts
                        for j in range(p_start, p_end - 1):
                            lon1, lat1 = pts[2 * j], pts[2 * j + 1]
                            lon2, lat2 = pts[2 * (j + 1)], pts[2 * (j + 1) + 1]
                            if not (
                                LA_LAT_MIN <= lat1 <= LA_LAT_MAX
                                and LA_LAT_MIN <= lat2 <= LA_LAT_MAX
                                and LA_LON_MIN <= lon1 <= LA_LON_MAX
                                and LA_LON_MIN <= lon2 <= LA_LON_MAX
                            ):
                                continue
                            u = get_nid(lat1, lon1)
                            v = get_nid(lat2, lon2)
                            if u == v:
                                continue
                            dist_m = max(1.0, road.haversine_m(lat1, lon1, lat2, lon2))
                            t_ff = dist_m / ff_mps
                            mlat = 0.5 * (lat1 + lat2)
                            mlon = 0.5 * (lon1 + lon2)

                            if ow_mode in ("F", "B"):
                                edge_u.append(u)
                                edge_v.append(v)
                                edge_len.append(dist_m)
                                edge_ff_s.append(t_ff)
                                edge_ff_mps.append(ff_mps)
                                edge_tier.append(tier)
                                edge_hwy_snap.append(is_hwy_snap)
                                edge_mlat.append(mlat)
                                edge_mlon.append(mlon)
                            if ow_mode in ("T", "B"):
                                edge_u.append(v)
                                edge_v.append(u)
                                edge_len.append(dist_m)
                                edge_ff_s.append(t_ff)
                                edge_ff_mps.append(ff_mps)
                                edge_tier.append(tier)
                                edge_hwy_snap.append(is_hwy_snap)
                                edge_mlat.append(mlat)
                                edge_mlon.append(mlon)
        shp_off = rec_end
        rec_idx += 1

    n_raw = len(node_lats)
    eu_arr = np.asarray(edge_u, dtype=np.int32)
    ev_arr = np.asarray(edge_v, dtype=np.int32)
    el_arr = np.asarray(edge_len, dtype=np.float32)
    ef_arr = np.asarray(edge_ff_s, dtype=np.float32)
    efmps_arr = np.asarray(edge_ff_mps, dtype=np.float32)
    etier_arr = np.asarray(edge_tier, dtype=np.int8)
    ehwy_arr = np.asarray(edge_hwy_snap, dtype=np.int8)
    emlat_arr = np.asarray(edge_mlat, dtype=np.float32)
    emlon_arr = np.asarray(edge_mlon, dtype=np.float32)

    adj = sparse.csr_matrix((np.ones(len(eu_arr), dtype=np.int8), (eu_arr, ev_arr)), shape=(n_raw, n_raw))
    _, labels = connected_components(adj, directed=True, connection="strong")
    counts = np.bincount(labels)
    main_c = int(np.argmax(counts))
    keep_nodes = np.where(labels == main_c)[0]
    remap = np.full(n_raw, -1, dtype=np.int32)
    remap[keep_nodes] = np.arange(len(keep_nodes), dtype=np.int32)

    nu = remap[eu_arr]
    nv = remap[ev_arr]
    mask = (nu >= 0) & (nv >= 0)
    nu, nv = nu[mask], nv[mask]
    el, ef, efmps = el_arr[mask], ef_arr[mask], efmps_arr[mask]
    etier, ehwy = etier_arr[mask], ehwy_arr[mask]
    emlat, emlon = emlat_arr[mask], emlon_arr[mask]

    order = np.argsort(ef)
    nu, nv = nu[order], nv[order]
    el, ef, efmps = el[order], ef[order], efmps[order]
    etier, ehwy = etier[order], ehwy[order]
    emlat, emlon = emlat[order], emlon[order]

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
        "edge_ff_mps": efmps[uniq_idx],
        "edge_tier": etier[uniq_idx],
        "edge_hwy_snap": ehwy[uniq_idx],
        "edge_mid_lat": emlat[uniq_idx],
        "edge_mid_lon": emlon[uniq_idx],
    }
    np.savez_compressed(LA_OSM_CACHE, **out)
    print(
        f"[LA-OSM] Saved strongly connected LA road network: "
        f"|V|={n_scc:,} nodes, |A|={len(out['edge_u']):,} directed arcs ({time.time() - t0:.1f}s)"
    )
    return out


def precompute_la_road_mapping(osm, metr):
    """
    Implements the pre-registered d_max = 1000.0 m + road-class arc assignment rule:
      - Corridor arcs (tier in {1, 2}) within D_MAX_SNAP_M = 1000.0 m of a METR-LA loop
        detector receive that detector's speed profile (with tier=1 arterial/ramp speeds
        capped above by 1.15 * edge_ff_mps).
      - All local/residential/service arcs (tier == 0) AND all corridor arcs farther than
        1000.0 m receive their static OSM free-flow speed (edge_sens_idx = -1).
      - Loop detector customer nodes snap to the nearest highway/corridor SCC node within
        300 m (falling back to the nearest overall SCC node if > 300 m).
    """
    cos_lat = math.cos(math.radians(LA_REF_LAT))
    sens_xy = np.column_stack(
        [(metr["sensor_lon"] - LA_REF_LON) * 111320.0 * cos_lat, (metr["sensor_lat"] - LA_REF_LAT) * 111320.0]
    )
    tree_sens = cKDTree(sens_xy)

    edge_xy = np.column_stack(
        [(osm["edge_mid_lon"] - LA_REF_LON) * 111320.0 * cos_lat, (osm["edge_mid_lat"] - LA_REF_LAT) * 111320.0]
    )
    edge_sens_dist_m, raw_sens_idx = tree_sens.query(edge_xy, k=1)
    etier = osm["edge_tier"].astype(np.int8)

    assigned_mask = (etier >= 1) & (edge_sens_dist_m <= D_MAX_SNAP_M)
    edge_sens_idx = np.where(assigned_mask, raw_sens_idx.astype(np.int32), -1).astype(np.int32)

    n_v = len(osm["node_lat"])
    eu = osm["edge_u"]
    ev = osm["edge_v"]
    eff = osm["edge_ff_s"].astype(np.float64)
    eff_mps = osm["edge_ff_mps"].astype(np.float64)
    elen = osm["edge_len_m"].astype(np.float64)

    csr_ff = sparse.csr_matrix((eff, (eu, ev)), shape=(n_v, n_v))
    csr_eid = sparse.csr_matrix((np.arange(1, len(eu) + 1, dtype=np.int32), (eu, ev)), shape=(n_v, n_v))

    node_xy = np.column_stack(
        [(osm["node_lon"] - LA_REF_LON) * 111320.0 * cos_lat, (osm["node_lat"] - LA_REF_LAT) * 111320.0]
    )
    k_all = min(16, n_v)
    all_dist_m, all_node_idx = tree_all_query = cKDTree(node_xy).query(sens_xy, k=k_all)

    hwy_edges = osm["edge_hwy_snap"] == 1
    hwy_nodes = np.unique(np.concatenate([eu[hwy_edges], ev[hwy_edges]]))
    n_sens = len(metr["sensor_ids"])
    sens_osm_node = np.empty(n_sens, dtype=np.int32)
    snap_dist_m = np.empty(n_sens, dtype=np.float32)

    if len(hwy_nodes) >= n_sens:
        k_hwy = min(16, len(hwy_nodes))
        hwy_dist_m, hwy_rel_idx = cKDTree(node_xy[hwy_nodes]).query(sens_xy, k=k_hwy)
    else:
        k_hwy = 0
        hwy_dist_m, hwy_rel_idx = None, None

    used_vertices = set()
    # Assign in order of closest primary snap so co-located directional detectors get distinct nearby vertices
    prim_d = hwy_dist_m[:, 0] if k_hwy > 0 else all_dist_m[:, 0]
    for s_i in np.argsort(prim_d):
        picked_v = -1
        picked_d = 0.0
        if k_hwy > 0:
            for r_k in range(k_hwy):
                d_cand = float(hwy_dist_m[s_i, r_k])
                v_cand = int(hwy_nodes[hwy_rel_idx[s_i, r_k]])
                if d_cand <= DETECTOR_NODE_CORRIDOR_SNAP_M and v_cand not in used_vertices:
                    picked_v = v_cand
                    picked_d = d_cand
                    break
        if picked_v < 0:
            for r_k in range(k_all):
                v_cand = int(all_node_idx[s_i, r_k])
                if v_cand not in used_vertices:
                    picked_v = v_cand
                    picked_d = float(all_dist_m[s_i, r_k])
                    break
        if picked_v < 0:
            picked_v = int(all_node_idx[s_i, 0])
            picked_d = float(all_dist_m[s_i, 0])
        used_vertices.add(picked_v)
        sens_osm_node[s_i] = picked_v
        snap_dist_m[s_i] = picked_d

    corridor_mask = etier >= 1
    diag = {
        "n_scc_nodes": int(n_v),
        "n_scc_edges": int(len(eu)),
        "d_max_snap_m": float(D_MAX_SNAP_M),
        "n_sensors_total": int(len(metr["sensor_ids"])),
        "n_sensors_unique_osm_nodes": int(len(np.unique(sens_osm_node))),
        "sensor_snap_median_m": round(float(np.median(snap_dist_m)), 2),
        "sensor_snap_max_m": round(float(np.max(snap_dist_m)), 2),
        "all_edges_to_sensor_median_m": round(float(np.median(edge_sens_dist_m)), 2),
        "all_edges_to_sensor_iqr_m": round(
            float(np.percentile(edge_sens_dist_m, 75) - np.percentile(edge_sens_dist_m, 25)), 2
        ),
        "corridor_edges_to_sensor_median_m": round(float(np.median(edge_sens_dist_m[corridor_mask])), 2),
        "assigned_edges_count": int(np.sum(assigned_mask)),
        "assigned_edges_pct": round(float(np.mean(assigned_mask) * 100.0), 2),
        "assigned_edges_median_dist_m": round(
            float(np.median(edge_sens_dist_m[assigned_mask])) if np.any(assigned_mask) else 0.0, 2
        ),
        "assigned_edges_p90_dist_m": round(
            float(np.percentile(edge_sens_dist_m[assigned_mask], 90)) if np.any(assigned_mask) else 0.0, 2
        ),
    }

    return {
        "csr_ff": csr_ff,
        "csr_eid": csr_eid,
        "edge_len_m": elen,
        "edge_ff_mps": eff_mps,
        "edge_tier": etier,
        "edge_sens_idx": edge_sens_idx,
        "edge_sens_dist_m": edge_sens_dist_m.astype(np.float32),
        "sens_osm_node": sens_osm_node,
        "sens_snap_dist_m": snap_dist_m,
        "sens_xy": sens_xy,
        "diagnostics": diag,
    }


@njit(nogil=True, cache=False)
def _integrate_paths_la_njit(osm_targets, preds, indptr, indices, data, elen, eff_mps, etier, esens, V_mps, D_road):
    n = osm_targets.shape[0]
    V_path = np.ones((n, n, 16), dtype=np.float64)
    T_stat = np.zeros((n, n), dtype=np.float64)
    t_hr = np.empty(16, dtype=np.float64)
    tot_all_m = 0.0
    tot_sens_m = 0.0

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
                eid = road._lookup_eid_njit(prv, cur, indptr, indices, data)
                if eid >= 0:
                    dm = elen[eid]
                    si = esens[eid]
                    ff_v = eff_mps[eid]
                    tot_all_m += dm
                    if si >= 0:
                        tot_sens_m += dm
                        cap_v = 1.15 * ff_v if etier[eid] == 1 else 100.0
                        for k in range(16):
                            vk = V_mps[si, k]
                            if vk > cap_v:
                                vk = cap_v
                            t_hr[k] += dm / vk
                    else:
                        dt_ff = dm / ff_v
                        for k in range(16):
                            t_hr[k] += dt_ff
                cur = prv
            dm_tot = D_road[i, j]
            sum_t = 0.0
            for k in range(16):
                tk = t_hr[k] if t_hr[k] > 1e-6 else dm_tot / 10.0
                V_path[i, j, k] = dm_tot / tk
                sum_t += tk
            T_stat[i, j] = sum_t / 16.0

    sens_pct = (tot_sens_m / tot_all_m * 100.0) if tot_all_m > 0.0 else 0.0
    return V_path, T_stat, sens_pct


def extract_la_paths_and_speeds(mapping, osm_targets, V_sens_16_kmh):
    osm_targets = np.ascontiguousarray(osm_targets, dtype=np.int32)
    csr_ff = mapping["csr_ff"]
    csr_eid = mapping["csr_eid"]
    _, preds = dijkstra(csr_ff, directed=True, indices=osm_targets, return_predecessors=True)
    preds = np.ascontiguousarray(preds, dtype=np.int32)
    D_road = road._compute_d_road_njit(
        osm_targets, preds, csr_eid.indptr, csr_eid.indices, csr_eid.data, mapping["edge_len_m"]
    )
    V_mps = np.ascontiguousarray(V_sens_16_kmh / 3.6, dtype=np.float64)
    V_path, T_stat, sens_pct = _integrate_paths_la_njit(
        osm_targets,
        preds,
        csr_eid.indptr,
        csr_eid.indices,
        csr_eid.data,
        mapping["edge_len_m"],
        mapping["edge_ff_mps"],
        mapping["edge_tier"],
        mapping["edge_sens_idx"],
        V_mps,
        D_road,
    )
    assert bool(road.osm_verify_fifo(D_road, V_path, L_SLICE_S, 1000)), "FIFO violation detected on LA V_path!"
    return np.ascontiguousarray(D_road), np.ascontiguousarray(V_path), np.ascontiguousarray(T_stat), float(sens_pct)


def classify_primary_outcome(theta_glob: float, delta_pct: float, p_val: float) -> str:
    """
    Mutually exclusive & exhaustive 5-case decision matrix based SOLELY on unscaled
    la_osm200 (Suite LA-A) using primary predictor Theta_glob:
      - Case 0 (0.45 <= Theta_glob <= 0.57): Pre-specified indeterminate boundary zone
        spanning the primary (0.501) and replicated (0.565) roots; inconclusive wrt
        threshold, report Delta and standardized residual vs LOOCV RMSE (1.7620%).
      - Cases 1-2 (Theta_glob > 0.57): Strict upper regime.
      - Cases 3-4 (Theta_glob < 0.45): Strict lower regime.
    """
    if THETA_INDET_BAND_LOW <= theta_glob <= THETA_INDET_BAND_HIGH:
        return "Case_0_Indeterminate_Boundary_Band_0.45_to_0.57"
    sig_gain = (delta_pct <= -1.0) and (p_val < 0.05)
    if theta_glob > THETA_INDET_BAND_HIGH and sig_gain:
        return "Case_1_Supported_Above_Threshold"
    if theta_glob > THETA_INDET_BAND_HIGH and not sig_gain:
        return "Case_2_Not_Supported_Falsified_Above_Threshold"
    if theta_glob < THETA_INDET_BAND_LOW and not sig_gain:
        return "Case_3_Consistent_Below_Threshold_Uninformative_Upper_Regime"
    return "Case_4_Threshold_Miscalibrated_Downward_Gain_Below_Threshold"


def run_suite_la_a(metr, mapping, workers=14):
    """
    Suite LA-A (Research Question A — Primary Confirmatory Out-of-Sample Test):
    Unscaled empirical METR-LA speeds (gamma=1.0, lambda=1.0) under LA_Async and LA_Sync_Control.
    """
    print("\n" + "=" * 92)
    print("[SUITE LA-A] PRIMARY REAL OUT-OF-SAMPLE TEST (Unscaled METR-LA, n in {20, 60, 120, 200})")
    print("=" * 92)
    V_async = metr["V_daytime_kmh"]
    V_sync = road.make_synchronous_speed_table(V_async)

    configs = [
        ("la_osm20", 20, 900.0, 1.0, 30, True),
        ("la_osm60", 60, 300.0, 3.0, 30, False),
        ("la_osm120", 120, 120.0, 5.0, 30, False),
        ("la_osm200", 200, 60.0, 15.0, 30, False),
    ]
    methods = [
        "Pure-Static-TD",
        "RR[Rad|Dist]",
        "RR[Rad|MeanTime]",
        "RR[Rad|TD]",
        "RR[Ger|TD]",
        "ILS-TD+",
        "ALNS-TD",
        "RDP-MD",
    ]

    summary_rows = []
    raw_rows = []

    for iname, n_nodes, t_serv, bud, runs, do_hk in configs:
        sel = road.select_sensor_subset(metr, mapping, n_nodes, region_mask=None, min_sep_m=250.0)
        n_eff = len(sel)
        osm_targets = mapping["sens_osm_node"][sel]

        for reg_idx, (reg_name, V_tbl) in enumerate([("LA_Async", V_async), ("LA_Sync_Control", V_sync)]):
            D_r, V_p, T_s, sens_path_pct = extract_la_paths_and_speeds(mapping, osm_targets, V_tbl)
            cl, rl = road.osm_build_cand_lists(T_s, min(28, n_eff - 1), min(60, n_eff - 1))
            cl_dist, rl_dist = road.osm_build_cand_lists(D_r, min(28, n_eff - 1), min(60, n_eff - 1))

            psi_glob = float(road.compute_network_phase_diagnostics(V_tbl[sel])["psi_async"])
            psi_loc, kap_edg, theta_loc = q1_exp.compute_local_edge_diagnostics_from_speed_tensor(V_p, cl, k_nn=10)
            theta_glob = psi_glob * kap_edg
            opt_hk = float(road.osm_held_karp_exact(D_r, V_p, L_SLICE_S, t_serv)) if do_hk else np.nan

            def run_one(task):
                m_name, r_i = task
                seed = 950000 + n_nodes * 1000 + reg_idx * 500 + r_i
                t_e = core.now() + bud
                if m_name == "Pure-Static-TD":
                    c, it = q1_exp.osm_solve_pure_static_rr(
                        D_r, V_p, T_s, L_SLICE_S, t_serv, cl, rl, 20, 0.04, seed, bud, t_e
                    )
                elif m_name == "RR[Rad|Dist]":
                    c, it = road.osm_solve_rr(
                        D_r, V_p, D_r, L_SLICE_S, t_serv, cl_dist, rl_dist, 1, 0, 20, 0.04, seed, bud, t_e
                    )
                elif m_name == "RR[Rad|MeanTime]":
                    c, it = road.osm_solve_rr(
                        D_r, V_p, T_s, L_SLICE_S, t_serv, cl, rl, 1, 0, 20, 0.04, seed, bud, t_e
                    )
                elif m_name == "RR[Rad|TD]":
                    c, it = road.osm_solve_rr(
                        D_r, V_p, T_s, L_SLICE_S, t_serv, cl, rl, 1, 1, 20, 0.04, seed, bud, t_e
                    )
                elif m_name == "RR[Ger|TD]":
                    c, it = road.osm_solve_rr(
                        D_r, V_p, T_s, L_SLICE_S, t_serv, cl, rl, 2, 1, 20, 0.04, seed, bud, t_e
                    )
                elif m_name == "ILS-TD+":
                    c, it = road.osm_run_ils_td_plus(D_r, V_p, L_SLICE_S, t_serv, cl, seed, t_e)
                elif m_name == "ALNS-TD":
                    c, it = road.osm_solve_alns_td(
                        D_r, V_p, T_s, L_SLICE_S, t_serv, cl, rl, 20, 0.08, seed, bud, t_e
                    )
                else:
                    c = road.osm_run_rdp_md(D_r, V_p, L_SLICE_S, t_serv, cl, seed)
                    it = 3
                return m_name, r_i, seed, float(c), int(it)

            tasks = [(m, r) for r in range(runs) for m in methods]
            res = {m: [] for m in methods}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for m_name, r_i, sd, c_val, it_val in ex.map(run_one, tasks):
                    res[m_name].append(c_val)
                    raw_rows.append(
                        {
                            "suite": "LA-A",
                            "instance": iname,
                            "regime": reg_name,
                            "n": n_eff,
                            "method": m_name,
                            "run_idx": r_i,
                            "seed": sd,
                            "drive_s": round(c_val, 4),
                            "iters": it_val,
                        }
                    )

            arr_ps = np.asarray(res["Pure-Static-TD"])
            arr_mt = np.asarray(res["RR[Rad|MeanTime]"])
            arr_td = np.asarray(res["RR[Rad|TD]"])
            arr_ger = np.asarray(res["RR[Ger|TD]"])

            d_td_ps = float((arr_td.mean() - arr_ps.mean()) / arr_ps.mean() * 100.0)
            p_td_ps = float(stats.mannwhitneyu(arr_td, arr_ps, alternative="two-sided").pvalue)

            d_td_mt = float((arr_td.mean() - arr_mt.mean()) / arr_mt.mean() * 100.0)
            p_td_mt = (
                float(stats.mannwhitneyu(arr_td, arr_mt, alternative="two-sided").pvalue)
                if np.std(arr_td - arr_mt) > 1e-9
                else 1.0
            )

            d_ger_td = float((arr_ger.mean() - arr_td.mean()) / arr_td.mean() * 100.0)
            p_ger_td = (
                float(stats.mannwhitneyu(arr_ger, arr_td, alternative="two-sided").pvalue)
                if np.std(arr_ger - arr_td) > 1e-9
                else 1.0
            )

            pred_delta_glob = FROZEN_OLS_GLOB_B0 + FROZEN_OLS_GLOB_B1 * theta_glob
            oos_res_pct = d_td_mt - pred_delta_glob
            oos_res_z = oos_res_pct / FROZEN_LOOCV_RMSE_GLOB_PCT
            decision_lbl = (
                classify_primary_outcome(theta_glob, d_td_mt, p_td_mt)
                if (iname == "la_osm200" and reg_name == "LA_Async")
                else ""
            )

            row = {
                "instance": iname,
                "regime": reg_name,
                "n": n_eff,
                "t_serv_s": t_serv,
                "budget_s": bud,
                "runs": runs,
                "sensor_path_len_pct": round(sens_path_pct, 2),
                "psi_global": round(psi_glob, 4),
                "psi_local_secondary": round(psi_loc, 4),
                "kappa_edge": round(kap_edg, 4),
                "theta_glob_primary": round(theta_glob, 4),
                "theta_loc_secondary": round(theta_loc, 4),
                "frozen_ols_pred_delta_pct": round(pred_delta_glob, 3),
                "oos_residual_pct": round(oos_res_pct, 3),
                "oos_residual_over_loocv_rmse": round(oos_res_z, 3),
                "opt_hk_s": round(opt_hk, 3) if not np.isnan(opt_hk) else np.nan,
                "pure_static_td_s": round(float(arr_ps.mean()), 2),
                "rad_dist_s": round(float(np.mean(res["RR[Rad|Dist]"])), 2),
                "rad_meantime_s": round(float(arr_mt.mean()), 2),
                "rad_td_s": round(float(arr_td.mean()), 2),
                "ger_td_s": round(float(arr_ger.mean()), 2),
                "ils_td_plus_s": round(float(np.mean(res["ILS-TD+"])), 2),
                "alns_td_s": round(float(np.mean(res["ALNS-TD"])), 2),
                "rdp_md_s": round(float(np.mean(res["RDP-MD"])), 2),
                "delta_td_vs_purestatic_pct": round(d_td_ps, 3),
                "p_td_vs_purestatic_raw": p_td_ps,
                "delta_td_vs_meantime_pct": round(d_td_mt, 3),
                "p_td_vs_meantime_raw": p_td_mt,
                "delta_ger_vs_rad_pct": round(d_ger_td, 3),
                "p_ger_vs_rad_raw": p_ger_td,
                "primary_decision_la200": decision_lbl,
            }
            summary_rows.append(row)
            print(
                f"  {iname:10s} [{reg_name:15s}] n={n_eff:3d} | Theta_glob={theta_glob:.3f} (pred={pred_delta_glob:+.2f}%) | "
                f"TD vs PureStat={d_td_ps:+.2f}% | TD vs MT={d_td_mt:+.2f}% (p={p_td_mt:.3g})"
            )

    df_main = pd.DataFrame(summary_rows)
    # Holm-Bonferroni correction across the 4 LA_Async scaling instances for Families H-LA1, H-LA2a, H-LA3
    async_idx = df_main.index[df_main["regime"] == "LA_Async"].tolist()
    for raw_col, holm_col in [
        ("p_td_vs_purestatic_raw", "p_td_vs_purestatic_holm4"),
        ("p_td_vs_meantime_raw", "p_td_vs_meantime_holm4"),
        ("p_ger_vs_rad_raw", "p_ger_vs_rad_holm4"),
    ]:
        df_main[holm_col] = np.nan
        p_sub = df_main.loc[async_idx, raw_col].values.tolist()
        p_adj = core.holm(p_sub)
        for i_row, pa in zip(async_idx, p_adj):
            df_main.loc[i_row, holm_col] = float(pa)

    df_main.to_csv(BASE_DIR / "results_la_oos_main.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(BASE_DIR / "results_la_oos_raw_seeds.csv", index=False)
    return df_main


def run_suite_la_b_stress(metr, mapping, workers=14):
    """
    Suite LA-B (Research Question B — Secondary Artificial Stress Grid):
    Strictly 9 homogeneous cells: lambda in {0.0, 0.5, 1.0} x gamma in {1.0, 2.0, 3.0}
    on la_osm200 with t_serv = 0.0 s, budget = 8.0 s, 15 runs per cell.
    Evaluated against frozen Phase-2 OLS without refitting; NEVER pooled with LA-A.
    """
    print("\n" + "=" * 92)
    print("[SUITE LA-B] SECONDARY ARTIFICIAL STRESS GRID (9 Cells on la_osm200, t_serv=0s, budget=8s)")
    print("=" * 92)
    sel200 = road.select_sensor_subset(metr, mapping, 200, region_mask=None, min_sep_m=250.0)
    osm_targets = mapping["sens_osm_node"][sel200]

    V_wd = metr["V_daytime_kmh"]
    V_max = np.max(V_wd, axis=1, keepdims=True)
    anom = (V_max / np.maximum(V_wd, 5.0)) - 1.0

    cells = []
    for lam in [0.0, 0.5, 1.0]:
        for gamma in [1.0, 2.0, 3.0]:
            V_a = np.clip(V_max / (1.0 + gamma * anom), 4.0, 130.0)
            V_s = road.make_synchronous_speed_table(V_a)
            V_mix = (1.0 - lam) * V_s + lam * V_a
            cells.append((lam, gamma, f"la_osm200_lam{lam:.1f}_g{gamma:.1f}", V_mix))

    rows = []
    bud = 8.0
    runs = 15
    for idx_cell, (lam, gamma, cid, V_tbl) in enumerate(cells):
        D_r, V_p, T_s, _ = extract_la_paths_and_speeds(mapping, osm_targets, V_tbl)
        cl, rl = road.osm_build_cand_lists(T_s, min(28, len(sel200) - 1), min(60, len(sel200) - 1))
        psi_glob = float(road.compute_network_phase_diagnostics(V_tbl[sel200])["psi_async"])
        psi_loc, kap_edg, theta_loc = q1_exp.compute_local_edge_diagnostics_from_speed_tensor(V_p, cl, k_nn=10)
        theta_glob = psi_glob * kap_edg

        def run_cell(task):
            m_name, r_i = task
            seed = 960000 + idx_cell * 100 + r_i
            t_e = core.now() + bud
            td_flag = 0 if m_name == "MeanTime" else 1
            c, _ = road.osm_solve_rr(D_r, V_p, T_s, L_SLICE_S, 0.0, cl, rl, 1, td_flag, 20, 0.04, seed, bud, t_e)
            return m_name, float(c)

        tasks = [(m, r) for r in range(runs) for m in ["MeanTime", "ClockTD"]]
        res = {"MeanTime": [], "ClockTD": []}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_name, c_val in ex.map(run_cell, tasks):
                res[m_name].append(c_val)

        amt = np.asarray(res["MeanTime"])
        atd = np.asarray(res["ClockTD"])
        d_pct = float((atd.mean() - amt.mean()) / amt.mean() * 100.0)
        p_val = float(stats.mannwhitneyu(atd, amt, alternative="two-sided").pvalue) if np.std(atd - amt) > 1e-9 else 1.0
        pred_glob = FROZEN_OLS_GLOB_B0 + FROZEN_OLS_GLOB_B1 * theta_glob
        pred_loc = FROZEN_OLS_LOC_B0 + FROZEN_OLS_LOC_B1 * theta_loc

        rows.append(
            {
                "cell_id": cid,
                "n": len(sel200),
                "lambda_phase": lam,
                "gamma_amp": gamma,
                "t_serv_s": 0.0,
                "budget_s": bud,
                "runs": runs,
                "psi_global": round(psi_glob, 4),
                "psi_local_secondary": round(psi_loc, 4),
                "kappa_edge": round(kap_edg, 4),
                "theta_glob_primary": round(theta_glob, 4),
                "theta_loc_secondary": round(theta_loc, 4),
                "meantime_mean_s": round(float(amt.mean()), 2),
                "clocktd_mean_s": round(float(atd.mean()), 2),
                "delta_td_vs_meantime_pct": round(d_pct, 3),
                "p_val": p_val,
                "frozen_pred_glob_pct": round(pred_glob, 3),
                "frozen_pred_loc_pct": round(pred_loc, 3),
            }
        )
        print(
            f"  {cid:26s} | Theta_glob={theta_glob:.3f} (pred={pred_glob:+.2f}%) | "
            f"Obs Delta={d_pct:+.2f}% (p={p_val:.3g})"
        )

    df_b = pd.DataFrame(rows)
    df_b.to_csv(BASE_DIR / "results_la_stress_9cells.csv", index=False)

    y = df_b["delta_td_vs_meantime_pct"].values
    xg = df_b["theta_glob_primary"].values
    xl = df_b["theta_loc_secondary"].values
    yg_hat = FROZEN_OLS_GLOB_B0 + FROZEN_OLS_GLOB_B1 * xg
    yl_hat = FROZEN_OLS_LOC_B0 + FROZEN_OLS_LOC_B1 * xl

    rg, pg = stats.pearsonr(xg, y)
    sg, spg = stats.spearmanr(xg, y)
    rmse_glob = float(np.sqrt(np.mean((y - yg_hat) ** 2)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_oos_glob = float(1.0 - np.sum((y - yg_hat) ** 2) / ss_tot) if ss_tot > 1e-12 else np.nan
    rmse_loc = float(np.sqrt(np.mean((y - yl_hat) ** 2)))
    r2_oos_loc = float(1.0 - np.sum((y - yl_hat) ** 2) / ss_tot) if ss_tot > 1e-12 else np.nan

    df_sum = pd.DataFrame(
        [
            {
                "suite": "LA-B_9cells_only",
                "n_cells": len(df_b),
                "pearson_r_theta_glob": round(float(rg), 4),
                "pearson_p_theta_glob": float(pg),
                "spearman_r_theta_glob": round(float(sg), 4),
                "spearman_p_theta_glob": float(spg),
                "frozen_ols_rmse_oos_glob_pct": round(rmse_glob, 4),
                "frozen_ols_r2_oos_glob": round(r2_oos_glob, 4),
                "frozen_ols_rmse_oos_loc_secondary_pct": round(rmse_loc, 4),
                "frozen_ols_r2_oos_loc_secondary": round(r2_oos_loc, 4),
            }
        ]
    )
    df_sum.to_csv(BASE_DIR / "results_la_stress_summary.csv", index=False)
    return df_b, df_sum


def main():
    parser = argparse.ArgumentParser(description="Pre-Registered OSM Los Angeles (METR-LA) Out-of-Sample Runner")
    parser.add_argument(
        "--verify-syntax-only",
        action="store_true",
        help="Verify imports, print full 64-char SHA-256 digests and hardware specs, and exit WITHOUT touching LA OSM.",
    )
    parser.add_argument(
        "--record-osm-sha256-only",
        action="store_true",
        help="Record download date, byte size, and 64-char SHA-256 of --osm-zip to results_la_osm_input_provenance.json BEFORE running LA.",
    )
    parser.add_argument(
        "--osm-zip",
        type=str,
        default=str(DEFAULT_LA_OSM_ZIP),
        help="Path to Geofabrik Southern California (.shp.zip) road shapefile archive (run ONLY after OSF registration).",
    )
    parser.add_argument("--workers", type=int, default=14, help="ThreadPoolExecutor worker count.")
    args = parser.parse_args()

    if args.verify_syntax_only:
        print_environment_and_hashes()
        return

    if args.record_osm_sha256_only:
        zp = Path(args.osm_zip)
        if not zp.exists():
            raise FileNotFoundError(f"OSM archive not found at {zp}")
        st_z = zp.stat()
        prov = {
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "osm_zip_filename": zp.name,
            "osm_zip_size_bytes": int(st_z.st_size),
            "osm_zip_file_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st_z.st_mtime)),
            "osm_zip_sha256": sha256_file(zp),
        }
        prov_path = BASE_DIR / "results_la_osm_input_provenance.json"
        with open(prov_path, "w", encoding="utf-8") as f:
            json.dump(prov, f, indent=2, ensure_ascii=False)
        print(json.dumps(prov, indent=2, ensure_ascii=False))
        return

    t_all = time.time()
    q1_exp.warmup_all_numba()
    metr = load_metr_la_daytime_kmh()
    osm_zip_p = Path(args.osm_zip)
    osm = load_la_osm_roadnet(osm_zip_p)
    mapping = precompute_la_road_mapping(osm, metr)

    if osm_zip_p.exists():
        st_z = osm_zip_p.stat()
        mapping["diagnostics"]["osm_zip_filename"] = osm_zip_p.name
        mapping["diagnostics"]["osm_zip_size_bytes"] = int(st_z.st_size)
        mapping["diagnostics"]["osm_zip_mtime_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st_z.st_mtime))
        mapping["diagnostics"]["osm_zip_sha256"] = sha256_file(osm_zip_p)

    sel200 = road.select_sensor_subset(metr, mapping, 200, region_mask=None, min_sep_m=250.0)
    _, _, _, sens_pct_200 = extract_la_paths_and_speeds(
        mapping, mapping["sens_osm_node"][sel200], metr["V_daytime_kmh"]
    )
    mapping["diagnostics"]["la_osm200_path_len_sensor_assigned_pct"] = round(sens_pct_200, 2)
    diag_path = BASE_DIR / "results_la_network_diagnostics.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(mapping["diagnostics"], f, indent=2, ensure_ascii=False)
    print(f"[LA-DIAG] Saved arc-to-detector snap diagnostics -> {diag_path}")

    run_suite_la_a(metr, mapping, workers=args.workers)
    run_suite_la_b_stress(metr, mapping, workers=args.workers)
    print(f"\n[DONE] Complete LA out-of-sample protocol finished in {(time.time() - t_all) / 60.0:.2f} min.")


if __name__ == "__main__":
    main()
