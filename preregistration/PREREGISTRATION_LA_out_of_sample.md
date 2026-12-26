# Preregistration (Step 2 — Out-of-Sample Test): Real-World Validation of the 3×2 R&R Components and the Exploratory Θ_glob Boundary Rule on the Directed OpenStreetMap Los Angeles Road Network (METR-LA)

- **Document Status:** Advisor-Approved OSF Preregistration Protocol — Finalized **BEFORE** Extracting the Los Angeles OSM Road Graph or Running Any LA Road-Network Optimization Experiments
- **Project Directory:** `C:\Users\ozgurbaris\Desktop\uludagV2\td_tsp_v2`
- **Target Journal:** *Journal of Heuristics* (Springer)
- **Authors:** Özgür Barış Ağbay (`202652096006@ogr.akdeniz.edu.tr`, ORCID: `0009-0003-1476-9785`, Primary Submitter) & Doç. Dr. Kerim Kürşat Çevik (`kcevik@akdeniz.edu.tr`, Co-Author / OSF Contributor)
- **Pre-Written Frozen LA Runner Script:** `td_rr_v2_la_out_of_sample.py` (`SHA-256: 61B0780C0A27E213D6B83BB451174E1E109F6EDD1F135D9BA920767691EB1A96`)

---

## 1. Study Information, Research Questions & Purpose

Following the Phase-1 factorial study (`PREREGISTRATION_v2_frozen.md`) and exploratory Phase-2 extensions (`S6–S11`) across 144 standard synchronous benchmarks, phase-shifted TSPLIB instances ($51 \le n \le 1323$), and the directed OpenStreetMap (OSM) Istanbul European-side road network ($|V|=259{,}521$, $|A|=456{,}884$, two-month empirical IBB Geohash cell speeds), three empirical findings and one exploratory boundary hypothesis emerged:

1. **Empirical Finding 1 (Full TD Cost Acceptance):** Evaluating true piecewise-linear time-dependent (TD) travel times in solution acceptance reduces actual drive time by `-3.40%` across 24 individual Istanbul calendar days at $n = 200$ (`-1.26%` to `-2.83%` on two-month weekday averages for $n \ge 60$) relative to pure static routing.
2. **Empirical Finding 2 ($\mathcal{O}(1)$ `MeanTime` Sufficiency on Istanbul):** In Istanbul (where evening congestion dominates: `73.8%` of Geohash cells peak between 15:00–22:00), $\mathcal{O}(1)$ static mean-time reinsertion (`RR[Rad|MeanTime]`) matches clock-aware reinsertion (`RR[Rad|TD]`) across 24 calendar days (`-0.04%`, 12 days better / 12 worse) and slightly outperforms it under fixed wall-clock budgets on two-month weekday averages (`0.00%` to `+0.44%`).
3. **Exploratory Boundary Hypothesis ($\Theta_{\text{glob}}$ Rule):** Pooling 16 synthetic phase-shifted `pcb442` variants and 12 real/stressed `ist_osm300` variants suggested that clock-aware reinsertion improves over `MeanTime` by at least `1.0%` ($\Delta \le -1.0\%$) when global phase divergence and local edge slowdown amplitude jointly exceed $\Theta^*_{\text{glob}} = 0.50$. Within Istanbul alone, however, correlation collapsed ($r = -0.15$) and reversed across 24 individual days ($r = +0.37$), showing that the pooled correlation ($r = -0.898$) was largely driven by between-domain separation. Even when Istanbul amplitudes were artificially doubled or tripled ($\Theta_{\text{glob}} = 0.56\text{--}0.81$), clock-aware reinsertion gained only `-0.21%` to `-0.34%`.

### Strict Separation of Research Questions (Real Out-of-Sample Test vs. Artificial Stress Grid)

To avoid conflating natural out-of-sample traffic with synthetic parameter sweeps, this preregistration separates the Los Angeles investigation into **two distinct research questions**:

- **Research Question A (Primary Confirmatory Out-of-Sample Test — Unscaled `Suite LA-A`):**  
  On **unscaled** empirical Los Angeles traffic (`metr_la_sensors_24h.csv`, $\gamma = 1.0, \lambda = 1.0$), where corridor loop detectors exhibit a genuine bi-modal morning–evening peak split (`38.2%` morning 06:00–11:00 vs. `59.9%` evening 15:00–22:00 peaks; mean pairwise peak difference `5.04 h`; sensor max/min ratio `2.08`), (i) does full TD acceptance (`MeanTime` / `Clock-TD` vs. `Pure-Static-TD`) replicate Istanbul's routing savings, (ii) does `la_osm200` confirm or falsify the frozen primary boundary rule ($\Theta^*_{\text{glob}} = 0.50$ for $\Delta \le -1.0\%$), and (iii) does tension-guided ruin remain neutral at $n \le 200$? **The primary pass/fail decision rule (Section 6.3) depends exclusively on unscaled `la_osm200` in `Suite LA-A`.**
- **Research Question B (Secondary Exploratory Stress Analysis — 9-Cell `Suite LA-B`):**  
  Across a controlled $3 \times 3 = 9$ grid of synthetic phase blending ($\lambda \in \{0.0, 0.5, 1.0\}$) and congestion amplification ($\gamma \in \{1.0, 2.0, 3.0\}$) on `la_osm200` ($t_{\text{serv}} = 0\text{ s}$), how strongly does urban spatial autocorrelation attenuate the slope $\partial \Delta / \partial \Theta_{\text{glob}}$ relative to the frozen Phase-2 OLS line? Because varying $\lambda$ and $\gamma$ induces correlation between $\Theta_{\text{glob}}$ and $\Delta$ partly by construction, **`Suite LA-B` is strictly a secondary stress diagnostic and cannot be used to claim out-of-sample validation if unscaled `Suite LA-A` fails to support the rule.**

---

## 2. Prior Data Exposure Declaration (Transparency)

- **Already Observed Prior to OSF Registration:** In exploratory experiment `S9`, aggregate 24-hour weekday PeMS loop-detector profiles from `metr_la_sensors_24h.csv` ($N = 207$ highway detectors; March–June 2012; Li et al., 2018; Jagadish et al., 2014) were summarized for Euclidean sensor statistics (morning peaks `38.2%`, evening peaks `59.9%`, coordinate–phase correlation $r = 0.221$, mean max/min ratio `2.08`) and tested only on straight-line Euclidean point sets (`metr_la16`, `metr_la60`, `metr_la120`) without `MeanTime` ablation, road network paths, or $\Theta$ metrics.
- **Strictly Unobserved & Uncomputed Prior to OSF Timestamp:**  
  1. No OpenStreetMap Los Angeles road archive (`socal-latest-free.shp.zip`) has been downloaded, clipped, or parsed.
  2. No directed LA road distance matrix $D_{\text{road}}$, arc-to-detector assignment diagnostics, or path-speed tensor $V_{\text{path}}[u, v, k]$ has been constructed.
  3. Neither **$\Theta_{\text{glob}}$**, **$\Theta_{\text{loc}}$**, **$\Psi_{\text{global}}$**, **$\Psi_{\text{local}}$**, nor **$\bar{\kappa}_{\text{edge}}$** has been computed for Los Angeles.
  4. No solver runs have been executed on OSM Los Angeles; `td_rr_v2_la_out_of_sample.py` was verified solely via `--verify-syntax-only`.

---

## 3. Exact Frozen Definitions of Primary & Secondary Indices

All predictor formulas and regression coefficients remain **100% locked** to Phase-2 (`td_rr_v2_q1_roadnet.py` and `td_rr_v2_q1_experiments.py`, `S11-B2`), over the daytime window $Z = 16$ (`06:00–22:00`, $L_{\text{slice}} = 3600\text{ s}$):

1. **Global Node-Phase Divergence ($\Psi_{\text{global}}$):**  
   For customer/detector $u \in \{0, \dots, n-1\}$ with 16-hour speed profile $M_u \in \mathbb{R}^{16}$, let $\tilde{m}_u = (M_u - \bar{M}_u)/\max(\|M_u - \bar{M}_u\|_2, 10^{-9})$ (or $0$ if norm $< 10^{-8}$). Then:
   $$\Psi_{\text{global}} = 1 - \frac{2}{n(n-1)} \sum_{0 \le u < v < n} \langle \tilde{m}_u, \tilde{m}_v \rangle \in [0, 2]$$

2. **Local Edge Slowdown Amplitude ($\bar{\kappa}_{\text{edge}}$):**  
   Let $\mathcal{N}_{K}(u)$ denote node $u$'s $K = \min(10, n - 1)$ nearest candidate targets ordered by symmetrized static mean travel time $0.5(T_{\text{stat}}(u, v) + T_{\text{stat}}(v, u))$. Over these $n K$ directed shortest paths:
   $$\bar{\kappa}_{\text{edge}} = \frac{1}{n K} \sum_{u=0}^{n-1} \sum_{v \in \mathcal{N}_{K}(u)} \left( \frac{\max_{k \in \{0..15\}} V_{\text{path}}[u, v, k]}{\min_{k \in \{0..15\}} V_{\text{path}}[u, v, k]} - 1 \right)$$

3. **Sole Primary Composite Predictor, Empty-Gap Interpolation Caveat & Indeterminate Boundary Band:**
   $$\Theta_{\text{glob}} = \Psi_{\text{global}} \cdot \bar{\kappa}_{\text{edge}}, \qquad \Theta^*_{\text{glob}} = 0.50 \quad (\text{exact Phase-2 OLS root } 0.5011;\; \text{LOOCV RMSE} = 1.762\%)$$
   with **frozen zero-refitting OLS prediction line**:
   $$\hat{\Delta}_{\text{OLS}}(\Theta_{\text{glob}}) = +0.4875 - 2.9684\,\Theta_{\text{glob}} \quad (\text{in percent, where } \Delta < 0 \text{ favors Clock-TD over MeanTime}).$$
   *Data-gap interpolation & replication shift:* In `S11-B2`, synthetic `pcb442` points lie solely in $[0, 0.002]$ or $[0.79, 3.40]$ with no synthetic data inside $(0.002, 0.79)$, while Istanbul points lie in $[0, 0.81]$ with no internal relationship; in an independent 2-core second-machine replication by the co-author, the pooled OLS root ($r = -0.938$) shifted from **$0.501$ to $0.565$**. Because both the primary point estimate ($\hat{\Theta}_{\text{glob}} = 0.52 \implies \hat{\Delta}_{\text{OLS}} = -1.06\%$, vs. $\text{LOOCV RMSE} = 1.76\%$) and the $\pm 0.06$ replication shift sit right on the boundary, we pre-specify an **indeterminate boundary band $\Theta_{\text{glob}}^{\text{obs}} \in [0.45, 0.57]$** (enclosing $0.50 \pm 0.05$ and the replicated root $0.565$) inside which threshold classification is declared inconclusive and only $\Delta_{\text{obs}}$, raw residual $e_{\text{OOS}} = \Delta_{\text{obs}} - \hat{\Delta}_{\text{OLS}}$, and standardized residual $e_{\text{OOS}} / \text{RMSE}_{\text{LOOCV}}$ are reported. **$\Theta_{\text{glob}}$ is the sole predictor that enters the confirmatory decision matrix (Section 6.3).**

4. **Descriptive Secondary Diagnostic Only (Excluded from Decision Rule):**  
   Local neighbor-path phase divergence $\Psi_{\text{local}}$ (mean $1 - r$ among $\tilde{p}_{u,a} = V_{\text{path}}[u, v_a, \cdot]$ for $v_a \in \mathcal{N}_K(u)$) and $\Theta_{\text{loc}} = \Psi_{\text{local}} \cdot \bar{\kappa}_{\text{edge}}$ ($\Theta^*_{\text{loc}} = 0.074$; frozen OLS $\hat{\Delta}_{\text{loc}} = +0.1104 - 15.0168\,\Theta_{\text{loc}}$) will be reported in supplementary columns for completeness **only** and will play **zero role** in hypothesis testing or outcome classification.

---

## 4. Out-of-Sample Los Angeles Dataset, Arc-Assignment Cutoff & Pre-Specified Limitations

1. **Detector Speed Matrix & Unit Conversion (`instances/real_traffic/metr_la_sensors_24h.csv`):**  
   All $N = 207$ PeMS freeway loop detectors (`lat in [34.0430, 34.2216]`, `lon in [-118.5368, -118.1829]`), columns `v_06 .. v_21` ($Z = 16$ daytime hours). Raw PeMS speeds are recorded in **miles per hour (mph)** and are converted to **km/h** via $1\text{ mph} = 1.609344\text{ km/h}$ (clipped to $[4.0, 130.0]\text{ km/h}$, i.e., $[1.111, 36.111]\text{ m/s}$). *(Note: $\Psi_{\text{global}}$, $\Psi_{\text{local}}$, and $\bar{\kappa}_{\text{edge}}$ are scale-invariant; converting mph to km/h ensures physical consistency with OSM free-flow speeds and customer service times $t_{\text{serv}}$.)*

2. **Directed OpenStreetMap Los Angeles Road Graph & Pre-Run Archive Provenance:**  
   - Source: Geofabrik Southern California OpenStreetMap archive (`socal-latest-free.shp.zip`, `© OpenStreetMap contributors`, ODbL), clipped to `lat in [34.013, 34.252]`, `lon in [-118.567, -118.153]` (`±0.03°` buffer around all 207 detectors). Because `socal-latest-free.shp.zip` is rolling-updated on Geofabrik, **prior to parsing the road graph or running any optimization (`python td_rr_v2_la_out_of_sample.py --record-osm-sha256-only`), the exact UTC download date, byte length, and full 64-character SHA-256 digest of the downloaded archive will be recorded into `results_la_osm_input_provenance.json` and uploaded as an OSF supplementary provenance file.**
   - Preserves forward (`F`), reverse (`T`), and bidirectional (`B`) `oneway` rules and extracts the largest **directed strongly connected component (SCC)**.

3. **Pre-Specified Highway-Detector Arc Assignment Cutoff ($d_{\max} = 1{,}000\text{ m}$) & Local-Street Protection:**  
   Because METR-LA's 207 detectors are freeway loop detectors, assigning nearest-detector speeds unconditionally to all OSM arcs would falsely impose freeway speeds and freeway congestion profiles onto residential and service streets. Therefore, the following deterministic two-part rule is locked in `td_rr_v2_la_out_of_sample.py`:
   - **Corridor Eligibility & Maximum Distance ($d_{\max} = 1{,}000\text{ m}$):** A directed OSM arc $e$ is assigned the 16-hour speed profile of its nearest METR-LA detector $\sigma(e)$ (planar midpoint distance at $\varphi_0 = 34.13^\circ$) **if and only if**:
     1. $e$ belongs to a highway/arterial corridor class (`motorway`, `motorway_link`, `trunk`, `trunk_link`, `primary`, `primary_link`, `secondary`, `secondary_link`), **AND**
     2. its planar midpoint-to-detector distance satisfies $d(e, \sigma(e)) \le d_{\max} = 1{,}000\text{ m}$.  
     On non-mainline corridor arcs (`motorway_link`, `trunk_link`, `primary`, `primary_link`, `secondary`, `secondary_link`), assigned hourly detector speeds are capped above at $1.15 \times v_{\text{ff},e}$ so ramps and arterials never exceed physical design speeds during free-flow hours while retaining congestion slowdowns.
   - **Fallback Rule Beyond $1{,}000\text{ m}$ and on All Local Streets:** Every arc with $d(e, \sigma(e)) > 1{,}000\text{ m}$ **and** every local/access street (`tertiary`, `tertiary_link`, `unclassified`, `residential`, `living_street`, `service`) is assigned its **time-invariant OSM road-class free-flow speed** $v_e(k) \equiv v_{\text{ff},e}$ across all $k \in \{0,\dots,15\}$.
   - **Detector-to-Node Snapping:** Each of the 207 detectors is snapped to its nearest distinct highway/corridor SCC vertex within `300 m` (falling back to the nearest distinct SCC vertex if `> 300 m`), ensuring all 207 detectors map to unique vertices so `la_osm200` has exact size $n = 200$.
   - **Mandatory Spatial Mapping Diagnostics (`results_la_network_diagnostics.json`):** The runner automatically records and reports: (i) median and IQR arc-to-detector distance across all SCC arcs, (ii) median distance across corridor arcs, (iii) count, percentage, median distance, and 90th-percentile distance of detector-assigned arcs ($\le 1{,}000\text{ m}$), (iv) median and max detector-to-OSM-vertex snap distance, and (v) the exact percentage of total shortest-path distance in `la_osm200` traversed on detector-assigned corridor arcs versus static fallback arcs.

4. **Pre-Specified Dataset Limitations (To Be Stated Explicitly in the Manuscript):**
   - **Limitation L1 (Highway Detector Customer Nodes):** Customer stops in `la_osm20..200` correspond to freeway corridor detector coordinates rather than residential or commercial parcel addresses; thus `Suite LA-A` represents inter-corridor metropolitan trunk/distribution routing rather than last-mile residential doorstep delivery.
   - **Limitation L2 (Temporal Gap Between 2012 PeMS Speeds and Modern OSM Topology):** METR-LA speeds were recorded in March–June 2012 whereas the Geofabrik OSM road network reflects current road geometry; minor ramp or lane changes between 2012 and the current OSM extract introduce structural alignment noise.
   - **Limitation L3 (Single Aggregate Weekday Profile Only — No Multi-Day LA Replication):** The frozen package contains only the aggregate 24-hour weekday speed profile (`metr_la_sensors_24h.csv`); raw single-day PeMS profiles are not included. Consequently, Istanbul's 24-day single-day variability and day-by-day correlation check (`S11-B1`) **cannot** be replicated on Los Angeles and will be reported explicitly as an out-of-sample scope limitation.
   - **Limitation L4 (Systematic Asymmetry in Arc-Speed Assignment Between Istanbul and Los Angeles):** In Istanbul (`S11`), all directed road arcs received empirical time-varying speeds from the nearest of $1{,}077$ urban Geohash cells, whereas in Los Angeles (`d_max = 1,000 m` + corridor filter) local/residential/service streets and arcs beyond $1{,}000\text{ m}$ retain time-invariant free-flow speeds ($\kappa_e = 0$). Traversing constant-speed local access segments systematically dilutes path-integrated amplitude $\bar{\kappa}_{\text{edge}}$ downward relative to raw corridor speeds and alters path-level $\Psi_{\text{local}}$ relative to node-level $\Psi_{\text{global}}$; this cross-city measurement asymmetry will be reported explicitly alongside `la_osm200_path_len_sensor_assigned_pct`.

---

## 5. Frozen Test Suites, Cell Counts, Solvers & Execution Protocol

### 5.1. Exact Separation of Test Suites and Cell Counts

1. **`Suite LA-A` — Primary Real Out-of-Sample Test (`4` Unscaled Scaling Instances × `2` Regimes):**  
   Deterministic spatial subset selection (`min_sep_m = 250 m`) from the 207 detectors under **`LA_Async`** (empirical speeds) and **`LA_Sync_Control`** ($s_u \equiv 0$, spatial phase differences removed while preserving each detector's mean speed):
   - `la_osm20`: $n = 20$, $t_{\text{serv}} = 900\text{ s}$, wall-clock budget $1.0\text{ s}$, `30` runs (+ exact Held-Karp $\text{OPT}_{\text{HK}}$)
   - `la_osm60`: $n = 60$, $t_{\text{serv}} = 300\text{ s}$, wall-clock budget $3.0\text{ s}$, `30` runs
   - `la_osm120`: $n = 120$, $t_{\text{serv}} = 120\text{ s}$, wall-clock budget $5.0\text{ s}$, `30` runs
   - `la_osm200`: $n = 200$, $t_{\text{serv}} = 60\text{ s}$, wall-clock budget $15.0\text{ s}$, `30` runs (**sole primary boundary test cell**).

2. **`Suite LA-B` — Secondary Artificial Stress Grid (Strictly `9` Homogeneous Cells on `la_osm200`):**  
   Evaluated on the same 200-node subset with homogeneous **$t_{\text{serv}} = 0\text{ s}$**, wall-clock budget **$8.0\text{ s}$**, and **`15` runs** per cell (matching Istanbul `S11-B2` protocol):
   $$\text{anom}_{s,k} = \frac{v^{\max}_s}{\max(v_{s,k}, 5.0)} - 1, \quad V_a(\gamma) = \text{clip}\!\left(\frac{v^{\max}_s}{1 + \gamma\,\text{anom}_{s,k}},\, 4.0,\, 130.0\right), \quad V_{\text{mix}}(\lambda, \gamma) = (1 - \lambda) V_{\text{sync}}(\gamma) + \lambda V_a(\gamma)$$
   across $\lambda \in \{0.0, 0.5, 1.0\} \times \gamma \in \{1.0, 2.0, 3.0\}$ (**$3 \times 3 = 9$ cells total**, where cell $(\lambda=1.0, \gamma=1.0)$ already represents unscaled speeds at $t_{\text{serv}} = 0\text{ s}, B = 8.0\text{ s}$).
   - **Unambiguous Regression Membership Rule:** The secondary `LA-B` correlation and frozen-OLS $\text{RMSE}_{\text{OOS}}$ / $R^2_{\text{OOS}}$ evaluation includes **strictly these $N = 9$ homogeneous `LA-B` cells ($t_{\text{serv}} = 0\text{ s}, B = 8.0\text{ s}$)**. Unscaled `la_osm200` from `Suite LA-A` ($t_{\text{serv}} = 60\text{ s}, B = 15.0\text{ s}$) is evaluated separately as the single primary real-world test point and is **never** pooled into the 9-cell `LA-B` regression.

### 5.2. Frozen Solver Arms, Hyperparameters & Seeds

- **Solvers (`Suite LA-A`):** `Pure-Static-TD`, `RR[Rad|Dist]`, `RR[Rad|MeanTime]`, `RR[Rad|TD]`, `RR[Ger|TD]`, `ILS-TD+`, `ALNS-TD`, `RDP-MD`, plus exact Held-Karp $\text{OPT}_{\text{HK}}$ on `la_osm20`. (`Suite LA-B` runs `RR[Rad|MeanTime]` and `RR[Rad|TD]`.)
- **Locked Hyperparameters:** Zero retuning (`mmax = 20, dev0 = 0.04, K_cand = 28, K_rad = 60` for R&R; `mmax = 20, dev0 = 0.08` for `ALNS-TD`).
- **Locked Random Seeds:** `950000 + n * 1000 + regime_idx * 500 + run_idx` for `Suite LA-A`; `960000 + cell_idx * 100 + run_idx` for `Suite LA-B`.

---

## 6. Explicit Quantitative Predictions, Statistical Plan & Exhaustive Decision Matrix

### 6.1. Concrete Pre-Execution Quantitative Predictions for Unscaled `la_osm200` (`Suite LA-A`)

Prior to extracting the LA road graph, we derive an explicit numeric interval for unscaled `la_osm200` (`LA_Async`) from published `S9` detector statistics (`slowdown = 2.08`, i.e., raw detector $\kappa \approx 1.08$; bi-modal split `38.2%` morning / `59.9%` evening) and our road-network damping model:
- **Predicted Global Phase Divergence:** $\Psi_{\text{global}} \in [0.70, 0.95]$ (exceeding unimodal Istanbul's `0.637` due to the morning/evening corridor split).
- **Predicted Path-Integrated Slowdown Amplitude:** $\bar{\kappa}_{\text{edge}} \in [0.45, 0.75]$ (harmonic path integration plus static free-flow fallback on arcs $> 1{,}000\text{ m}$ or local links damps raw detector $\kappa \approx 1.08$ by roughly `0.42×–0.70×`, analogous to Istanbul's `0.75 -> 0.465` damping).
- **Concrete Interval & Point Prediction for Primary Index $\Theta_{\text{glob}}$ on Unscaled `la_osm200`:**
  $$\Theta_{\text{glob}}^{\text{pred}} \in [0.32,\; 0.71], \qquad \text{central point estimate } \hat{\Theta}_{\text{glob}} = 0.52.$$
- **Expected Gain Under the Frozen Phase-2 OLS Line ($\hat{\Delta}(\Theta_{\text{glob}}) = +0.4875 - 2.9684\,\Theta_{\text{glob}}$):**  
  Plugging the predicted interval $[0.32, 0.71]$ and central estimate $0.52$ directly into the frozen OLS equation yields:
  $$\hat{\Delta}_{\text{OLS}} \in [-1.62\%,\; -0.46\%], \qquad \text{point prediction at } \Theta_{\text{glob}} = 0.52:\;\; \hat{\Delta}_{\text{OLS}}(0.52) = -1.06\%.$$
  Once $\Theta_{\text{glob}}^{\text{obs}}$ is measured on `la_osm200`, we will report the exact zero-parameter point prediction $\hat{\Delta}_{\text{OLS}}(\Theta_{\text{glob}}^{\text{obs}}) = +0.4875 - 2.9684\,\Theta_{\text{glob}}^{\text{obs}}$, its raw out-of-sample residual $e_{\text{OOS}} = \Delta_{\text{obs}} - \hat{\Delta}_{\text{OLS}}(\Theta_{\text{glob}}^{\text{obs}})$, and its standardized residual $e_{\text{OOS}} / \text{RMSE}_{\text{LOOCV}}$ relative to the Phase-2 LOOCV RMSE of $1.762\%$.
- **Predictions for Other Confirmatory Families on Unscaled `Suite LA-A`:**
  - **P1 (`H-LA1` — TD Acceptance Advantage):** On unscaled `LA_Async`, `RR[Rad|TD]` and `RR[Rad|MeanTime]` will beat `Pure-Static-TD` by **`-1.5%` to `-4.5%`** for $n \ge 60$ ($p_{\text{Holm}(4)} < 0.05$).
  - **P3 (`H-LA3` — Tension-Guided Ruin at $n \le 200$):** `RR[Ger|TD]` vs. `RR[Rad|TD]` will show $|\Delta| < 0.5\%$ ($p_{\text{Holm}(4)} \ge 0.05$) across $n \in \{20, 60, 120, 200\}$, replicating Istanbul `S11-A`.

### 6.2. Confirmatory & Secondary Statistical Plan

1. **Primary Confirmatory Families on Unscaled `Suite LA-A` (`LA_Async`):**
   - **Family `H-LA1`:** 4 two-sided Mann–Whitney U tests (`RR[Rad|TD]` vs. `Pure-Static-TD` on `la_osm20, 60, 120, 200`) with Holm–Bonferroni correction ($m = 4$).
   - **Family `H-LA2` (Primary Boundary Rule Test on Unscaled `la_osm200`):** Single primary confirmatory test comparing `RR[Rad|TD]` vs. `RR[Rad|MeanTime]` (`30` runs each, two-sided Mann–Whitney U $\alpha = 0.05$ paired with practical effect criterion $\Delta \le -1.0\%$) against observed $\Theta_{\text{glob}} \gtrless 0.50$ (classified via Section 6.3). Scaling instances `la_osm20, 60, 120` are additionally reported with Holm–Bonferroni ($m = 4$).
   - **Family `H-LA3`:** 4 two-sided Mann–Whitney U tests (`RR[Ger|TD]` vs. `RR[Rad|TD]` on `la_osm20, 60, 120, 200`) with Holm–Bonferroni ($m = 4$).
2. **Secondary Exploratory Stress Analysis on `Suite LA-B` (`N = 9` Homogeneous Cells Only):**  
   Report Pearson $r(\Theta_{\text{glob}}, \Delta\%)$, Spearman $\rho$, and zero-refitting out-of-sample $\text{RMSE}_{\text{OOS}}$ and $R^2_{\text{OOS}}$ relative to $\hat{\Delta}(\Theta_{\text{glob}}) = +0.4875 - 2.9684\,\Theta_{\text{glob}}$. **No threshold or slope will be refitted as a confirmatory rule.**

### 6.3. Mutually Exclusive & Collectively Exhaustive Primary Decision Matrix (Unscaled `la_osm200` Only)

Let $\Theta_{\text{glob}}^{\text{obs}}$ and $\Delta_{\text{obs}} = (\bar{c}_{\text{TD}} - \bar{c}_{\text{MT}})/\bar{c}_{\text{MT}} \times 100\%$ (with two-sided Mann–Whitney $p$-value $p_{\text{MWU}}$) denote the single unscaled `la_osm200` (`LA_Async`) outcome. Incorporating the pre-specified indeterminate boundary band $[0.45, 0.57]$ (Section 3.3), the five cases below partition all possible outcomes cleanly with zero overlap; in every case, both $e_{\text{OOS}}$ and $e_{\text{OOS}} / 1.762\%$ are reported:

|Case|Condition on Unscaled `la_osm200` (`LA_Async`)|Pre-Committed Scientific Conclusion (Zero Post-Hoc Refitting)|
|:---|:---|:---|
|**Case 0 — Indeterminate Boundary Band (Inconclusive wrt Threshold)**|$0.45 \le \Theta_{\text{glob}}^{\text{obs}} \le 0.57$ *(regardless of $\Delta_{\text{obs}}$)*|**Inconclusive regarding threshold location:** $\Theta_{\text{glob}}^{\text{obs}}$ falls inside the pre-specified uncertainty band spanning the primary ($0.501$) and replicated ($0.565$) interpolated roots where $\hat{\Delta}_{\text{OLS}} \approx -1\%$ sits within noise ($\text{LOOCV RMSE} = 1.76\%$). No binary confirmation or falsification of $\Theta^*_{\text{glob}}$ is claimed; report $\Delta_{\text{obs}}$, $p_{\text{MWU}}$, $e_{\text{OOS}}$, and $e_{\text{OOS}} / 1.762\%$ directly.|
|**Case 1 — Rule Supported Above Threshold**|$\Theta_{\text{glob}}^{\text{obs}} > 0.57$ **AND** $(\Delta_{\text{obs}} \le -1.0\% \text{ with } p_{\text{MWU}} < 0.05)$|**Out-of-sample support:** Unambiguously above both primary and replicated cutoffs, the frozen rule predicts and observes a $\ge 1\%$ clock-aware reinsertion gain on a real bi-modal road network.|
|**Case 2 — Rule Not Supported (Falsified Above Threshold)**|$\Theta_{\text{glob}}^{\text{obs}} > 0.57$ **AND** $(\Delta_{\text{obs}} > -1.0\% \text{ OR } p_{\text{MWU}} \ge 0.05)$|**Rule not supported on real road networks:** Even strictly above the $[0.45, 0.57]$ uncertainty band (including attenuated gains such as $-0.2\%$ to $-0.8\%$ or null effects), the boundary rule fails on real road graphs. **No threshold is revised or refitted; any alternative threshold observed on `LA-B` is strictly exploratory**, and practical `Clock-TD` gains $\ge 1\%$ are restricted to synthetic wave fields.|
|**Case 3 — Consistent Below Threshold, Uninformative on Upper Regime**|$\Theta_{\text{glob}}^{\text{obs}} < 0.45$ **AND** $(\Delta_{\text{obs}} > -1.0\% \text{ OR } p_{\text{MWU}} \ge 0.05)$ (e.g., $\Delta_{\text{obs}} \approx 0\%$)|**Consistent below cutoff, upper regime untested in natural traffic:** Replicates $\mathcal{O}(1)$ `MeanTime` sufficiency on a second metropolitan road network and does not contradict $\Theta^*_{\text{glob}}$, **but provides no natural-traffic evidence that $\Theta_{\text{glob}} > 0.57$ yields $\Delta \le -1.0\%$**. The upper regime remains unvalidated on unscaled real cities (`LA-B` reported solely as synthetic stress).|
|**Case 4 — Rule Not Supported (Falsified Below Threshold)**|$\Theta_{\text{glob}}^{\text{obs}} < 0.45$ **AND** $(\Delta_{\text{obs}} \le -1.0\% \text{ with } p_{\text{MWU}} < 0.05)$|**Rule not supported (threshold miscalibrated upward):** Bi-modal real corridors achieve $\ge 1\%$ clock-aware gains even strictly below $0.45$. The frozen rule is rejected; any downward recalibration is strictly exploratory.|

---

## 7. Hardware Environment, Full SHA-256 Digests & Stopping Rule

### 7.1. Execution Hardware & Software Environment

- **CPU:** Intel(R) Core(TM) i7-14650HX (`16` physical cores, `24` logical processors; `14` worker threads locked in `ThreadPoolExecutor`)
- **Memory & OS:** `31.6 GB` physical RAM, `Windows-11-10.0.26300-SP0` (`AMD64`)
- **Runtime Stack:** Python `3.14.7`, Numba `0.68.0` (`@njit(nogil=True)`), NumPy `2.5.3`, SciPy `1.18.1`, Pandas `3.0.6`

### 7.2. Full 64-Character SHA-256 Digests of Pre-Committed Scripts & Frozen Inputs

|Artifact / Script|Role|Full 64-Character SHA-256 Digest|
|:---|:---|:---|
|`td_rr_v2.py`|Frozen Phase-1 Core Solver|`085B1776FBC6490F442EE22D5C0FE7DD1881ED5047E028CBEA053CFEF1970EC2`|
|`PREREGISTRATION_v2_frozen.md`|Frozen Phase-1 Preregistration|`BDA423F5B3BFE2A64DDE76E23BA7697707DBDF4BBCB0A0409DF85EB5F478D790`|
|`tuned_params.json`|Frozen Phase-1 Hyperparameters|`3B8B9ED8CDFE20178D13E8FE7A033F10B3AB4DA07FBFA9C37715F21925282CE1`|
|`metr_la_sensors_24h.csv`|Frozen METR-LA 207-Detector Input|`EF47EBDA9DACCE2054D636C8FF10113DB16941FF40D34BDB556F9C933F58A998`|
|`td_rr_v2_supp.py`|Phase-2 Supplementary Baselines|`BBED07559C6B50E11B43C5D8F634A3C8DF2D791DF817A2CEC920158C549563B7`|
|`td_rr_v2_std_bench.py`|Standard Synchronous Benchmarks|`B4EC0909A67027A68DA99AAAAACC8DC7DFA66DEA7BA4576B76A0D0468B8DBD7F`|
|`td_rr_v2_real_and_alns.py`|ALNS-TD & S9 Data Builder|`7C75080CB2BC24D98618A6FBB19C66529136FE09401C7AACE0BFEF5EB38985CB`|
|`td_rr_v2_q1_roadnet.py`|Directed OSM Road-Network Engine|`8077A9F4D741B4FACB95A9E520A87EDCA9577CB11DBBC7041D51E52FDDE8593E`|
|`td_rr_v2_q1_experiments.py`|Istanbul S11 Experiment Suite|`A17EDC5F0B7F03A8D13A6ABC81128799BA44723C2057BE5E6441A4291C3DA5FD`|
|`td_rr_v2_ext_mip.py`|HiGHS Evaluator Validation Script|`DBA6752098293074159CF1C08B30BFE234678849166391BFCE2C659E6EE5A813`|
|`td_rr_v2_la_out_of_sample.py`|Pre-Written Frozen LA OOS Runner|`61B0780C0A27E213D6B83BB451174E1E109F6EDD1F135D9BA920767691EB1A96`|

### 7.3. Stopping Rule & Archival Commitment

1. After OSF registration timestamping (with Doç. Dr. Kerim Kürşat Çevik added as contributor), `socal-latest-free.shp.zip` will be placed in `instances/real_traffic/`, its download date and full 64-character SHA-256 will first be locked into `results_la_osm_input_provenance.json` (`--record-osm-sha256-only`, uploaded to OSF Files), and `python td_rr_v2_la_out_of_sample.py` will then be executed **exactly once** without altering any parameter, cutoff, band, seed, or distance rule.
2. All generated CSV/JSON outputs (`results_la_osm_input_provenance.json`, `results_la_oos_main.csv`, `results_la_oos_raw_seeds.csv`, `results_la_stress_9cells.csv`, `results_la_stress_summary.csv`, `results_la_network_diagnostics.json`) and the public OSF registration link will be archived in the repository regardless of which of Cases 0–4 occurs.
