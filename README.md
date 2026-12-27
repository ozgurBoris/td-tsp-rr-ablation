# Limits of Ruin & Recreate components in the time-dependent travelling salesman problem: an experimental analysis on synthetic, standard and two real urban road networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25683532.svg)](https://doi.org/10.5281/zenodo.25683532)

> **Reproducibility & Peer-Review Note:** Because *Journal of Heuristics* uses single-anonymous peer review, the frozen SHA-256-locked preregistration protocols (`preregistration/`) and solver source files (`code/`) are preserved verbatim without modification.

This repository contains the frozen solver code, preregistration protocols, sanitized HPC SLURM job templates, primary computational results from the National Center for High Performance Computing of Türkiye (**ITU UHeM**), cross-machine replication outputs, and reproduction scripts for:

> **Limits of Ruin & Recreate components in the time-dependent travelling salesman problem: an experimental analysis on synthetic, standard and two real urban road networks**  
> Özgür Barış Ağbay\* (ORCID: `0009-0003-1476-9785`), Kerim Kürşat Çevik (ORCID: `0000-0002-2921-506X`)  
> Department of Management Information Systems, Akdeniz University, Antalya, Türkiye  
> \*Corresponding author: `ozgurbarisagbay@gmail.com`

- **GitHub Repository:** [https://github.com/ozgurBoris/td-tsp-rr-ablation](https://github.com/ozgurBoris/td-tsp-rr-ablation)
- **OSF Out-of-Sample Preregistration (Los Angeles / METR-LA):** [https://doi.org/10.17605/OSF.IO/RXSP8](https://doi.org/10.17605/OSF.IO/RXSP8) (registered 28 November 2026 prior to processing the road archive or running any LA experiment)
- **Zenodo Archival Release (`v1.0.0`):** [https://doi.org/10.5281/zenodo.25683532](https://doi.org/10.5281/zenodo.25683532)

---

## Repository Structure

```text
.
├── code/                               # Frozen Python/Numba solvers & tuned parameters (SHA-256 verified)
│   ├── td_rr_v2.py                     # Core 3×2 R&R solver, FIFO IGP evaluator, Phase-1 baselines
│   ├── td_rr_v2_supp.py                # Recovered full S1–S8 script (UHeM job 585172, SHA 715ae0fd...)
│   ├── td_rr_v2_std_bench.py           # Synchronous benchmarks: Adamo (2020) & Cordeau (2014)
│   ├── td_rr_v2_real_and_alns.py       # S9 real speeds & ALNS-TD (SISR + Regret-2)
│   ├── td_rr_v2_q1_roadnet.py          # Directed OSM road-network builder & S11-A/C experiments
│   ├── td_rr_v2_q1_experiments.py      # S11-B1 (Istanbul 24 days) & S11-B2 (Theta boundary analysis)
│   ├── td_rr_v2_ext_mip.py             # Independent HiGHS piecewise-linear MILP cross-check
│   ├── td_rr_v2_la_out_of_sample.py    # OSF-preregistered Los Angeles (LA-A & LA-B) script
│   └── tuned_params.json               # Locked Phase-1 default configuration (m_max=20, dev_0=0.04)
├── preregistration/                    # Frozen Phase-1 local & Phase-3 OSF preregistration protocols
├── slurm/                              # Sanitized HPC SLURM templates (<ACCOUNT>, <PARTITION>, <PROJECT_DIR>, <VENV_DIR>)
├── results/
│   ├── uhem/                           # PRIMARY manuscript results (ITU UHeM Altay, Grant 016482023)
│   │   ├── job_582207_smoke/           # Hardware & environment smoke check (4 cores)
│   │   ├── job_582208_la_c64/          # LA-A, LA-B 9-cell stress test, raw seeds, diagnostics
│   │   ├── job_582208_s11b1_c64/       # Istanbul 24 real calendar days (S11-B1)
│   │   ├── job_582208_s11b2_c64/       # Exploratory Theta boundary surface & regression (S11-B2)
│   │   ├── job_582230_tam_c64/         # Dev, Test (H1–H4), Alpha (H5), S6–S10, S11-A/C, Adamo/Cordeau, HiGHS
│   │   └── job_585172_supp15_c64/      # S1–S5 robustness controls (7 Dec 2026)
│   ├── replication_workstation_i7/     # Secondary hardware check (Intel Core i7-14650HX, Appendix A only)
│   └── replication_cloud_e5/           # Secondary hardware check (2-core Intel Xeon E5-2680 v4, Appendix A only)
├── scripts/
│   ├── build_supplementary_en.py       # Regenerates English Online Resource 1 (ESM_1, Tables B1–B6)
│   ├── build_appendix_b.py             # Regenerates Turkish Appendix B archive (Tables B1–B5)
│   └── build_figures.py                # Regenerates Figs. 1–4 (PNG/PDF/SVG) & captions into generated_figures/
├── SHA256SUMS.txt                      # SHA-256 checksums of frozen code and preregistration files
├── requirements.txt                    # Exact pinned Python package versions
├── CITATION.cff                        # Valid CFF 1.2.0 citation metadata (v1.0.0)
└── LICENSE                             # MIT (code) / CC-BY-4.0 (results & documentation)
```

### Method Name Mapping (English Manuscript/Figures ↔ Raw CSV Labels)
To preserve exact byte-level provenance of the frozen CSV outputs, raw CSV files retain the original Turkish operator tags produced by `code/td_rr_v2.py`:

| English Manuscript / Figures | Raw CSV Column / Method Label | Meaning |
|---|---|---|
| `Rand` (`RR[Rand\|Stat]`, `RR[Rand\|TD]`) | `Rast` (`RR[Rast\|Stat]`, `RR[Rast\|TD]`) | Random ruin |
| `Rad` (`RR[Rad\|Stat]`, `RR[Rad\|TD]`) | `Rad` (`RR[Rad\|Stat]`, `RR[Rad\|TD]`) | Radial (Shaw) ruin |
| `Tens` (`RR[Tens\|Stat]`, `RR[Tens\|TD]`) | `Ger` (`RR[Ger\|Stat]`, `RR[Ger\|TD]`) | Tension-radial ruin |
| `ILS-Surr`, `MGA-Surr` | `ILS-Vekil`, `MGA-Vekil` | Static-surrogate ILS / MGA baselines |

---

## Primary Computational Environment (ITU UHeM)

All main-text tables, Online Resource 1 (`ESM_1.pdf`, Tables B1–B6), and data-driven figures are generated exclusively from `results/uhem/`:

- **Cluster:** ITU UHeM Altay full nodes (2 × Intel Xeon Platinum 8362, 64 physical cores, 503 GB RAM; Grant No. `016482023`).
- **Software stack (recorded in each `donanim.txt`):** Python `3.11.6`, NumPy `2.4.6`, SciPy `1.17.1`, Numba `0.68.1`, Pandas `3.1.2`.
- **Single-threaded inner kernels:** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` (parallelism is managed across independent runs via `--workers`).
- **Note on `job_585172_supp15_c64/`:** Contains byte-identical working copies of `results_dev_raw.csv`, `results_test_raw.csv`, `results_alpha_tests.csv`, and `tuned_params.json` copied from `job_582230_tam_c64/` during S2–S5 execution so all comparisons stay within the same cluster environment.

Secondary machine outputs (`results/replication_workstation_i7/` and `results/replication_cloud_e5/`) are provided solely for Appendix A cross-hardware verification (`r = 0.997` across 141 shared contrasts).

---

## Quick Verification & Reproduction

### 1. Verify frozen file integrity
```bash
sha256sum -c SHA256SUMS.txt
```

### 2. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Regenerate Online Resource 1 (ESM_1, Tables B1–B6) and Figures 1–4 directly from `results/uhem/`
```bash
python scripts/build_supplementary_en.py  # writes generated_appendix_b/ESM_1.{docx,md}
python scripts/build_figures.py           # writes generated_figures/Fig1..Fig4.{png,pdf,svg} + Sekil_Altyazilari.md
```

### 4. Re-running raw experiments (local CLI or HPC SLURM)
Raw third-party benchmark and road-network archives are not redistributed due to file size and third-party licensing; obtain them from their official sources and place them under `instances/` / `data/`:
- **TSPLIB instances:** Reinelt (1991), University of Heidelberg TSPLIB repository (`instances/*.tsp`, `*.opt.tour`).
- **Synchronous TD-TSP benchmarks:** Adamo et al. (2020), Cordeau et al. (2014), and Lera-Romero et al. (2022) public benchmark archives.
- **Istanbul hourly traffic speeds (Jan–Feb 2020):** Istanbul Metropolitan Municipality (IMM) Open Data Portal (`https://data.ibb.gov.tr`, Hourly Traffic Density Dataset).
- **Istanbul OSM road network:** BBBike.org Istanbul Shapefile extract (`https://download.bbbike.org/osm/bbbike/Istanbul/`, built with Geofabrik `osmium2shape-1.0`; `© OpenStreetMap contributors`, ODbL), OSM snapshot `2026-11-21T00:00:00Z`, downloaded on 22 November 2026 (`Istanbul.osm.shp.zip`, SHA-256: `5267E26BD4AED97F033564CEF4E08E892CD355AC948C047361CC6AF87E2E912C`).
- **Los Angeles highway speeds (METR-LA):** Li et al. (2018), ICLR 2018 (`https://openreview.net/forum?id=SJiHXGWAZ`, standard METR-LA 207-sensor traffic speed dataset).
- **Los Angeles OSM road network (Dual SHA-256 Provenance Note):** Downloaded from Geofabrik Southern California (`https://download.geofabrik.de/north-america/us/california/socal.html`) on 27 November 2026 (`socal-latest-free.shp.zip`, SHA-256: `22CA58E97384A1E2C11C19C17803B1007CC2B41CDF382C5855F8CAF61C43EF81`, recorded in `results/replication_workstation_i7/results_la_osm_input_provenance.json`). On ITU UHeM, `slurm/setup_uhem_tdtsp.sh` repacked only the road layer (`gis_osm_roads_free_1.*`) from that exact archive into `socal_roads_only.zip` (SHA-256: `E3A510505D171B7B2DD5692653B048EDBEF4FDB1C807D57A22B35B32565E73F8`, recorded in `results/uhem/job_582208_la_c64/results_la_network_diagnostics.json`).

**Local CLI example (Phase-1 solver):**
```bash
python code/td_rr_v2.py --stage selftest
python code/td_rr_v2.py --stage test --workers 8
```

Sanitized SLURM job templates are provided in `slurm/`; replace `<ACCOUNT>`, `<PARTITION>`, `<PROJECT_DIR>`, and `<VENV_DIR>` with your local HPC settings before submission.

---

## Acknowledgements

Computing resources used in this work were provided by the National Center for High Performance Computing of Türkiye (ITU UHeM) under grant number **016482023**. We also thank the Akdeniz University Artificial Intelligence and Data Science Application and Research Center for institutional support.

## License

- Source code (`code/`, `scripts/`, `slurm/`): **MIT License**
- Result CSVs, tables, and documentation (`results/`, `preregistration/`, `README.md`): **Creative Commons Attribution 4.0 International (CC BY 4.0)**
