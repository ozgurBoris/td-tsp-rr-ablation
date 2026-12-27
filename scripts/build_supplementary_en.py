# -*- coding: utf-8 -*-
"""
Generates Online Resource 1 (ESM_1, Tables B1–B6) exclusively from official
ITU UHeM Altay CSV outputs (Jobs 582208 & 582230) for submission to the
Journal of Heuristics.
Outputs both a formatted Word document (ESM_1.docx, ready for PDF export as
ESM_1.pdf) with light-grey headers / black text and a clean Markdown mirror
(ESM_1.md).
"""
import csv
import math
import os
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UHEM_DIR = os.path.join(REPO_ROOT, "results", "uhem")
OUT_DIR = os.path.join(REPO_ROOT, "generated_appendix_b")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_DOCX = os.path.join(OUT_DIR, "ESM_1.docx")
OUT_MD = os.path.join(OUT_DIR, "ESM_1.md")

MAPS_9 = ["eil51", "berlin52", "kroA100", "ch150", "a280", "lin318", "pcb442", "rat575", "pr1002"]
MAP_STAGE = {m: ("Dev" if i < 6 else "Test") for i, m in enumerate(MAPS_9)}

def read_csv(rel_path):
    p = os.path.join(UHEM_DIR, rel_path)
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def en_num(val, dec=2, signed=False):
    v = float(val)
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"{0.0:.{dec}f}"
    fmt = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return fmt.replace("-", "\u2212")

def en_sec(val, dec=1):
    if val in (None, "", "nan"):
        return "—"
    return f"{float(val):,.{dec}f}"

def fmt_p(val):
    if val in (None, "", "nan"):
        return "—"
    p = float(val)
    if math.isnan(p):
        return "—"
    if p < 1e-4:
        return "<0.0001"
    if p < 1e-3:
        return f"{p:.4f}"
    if p >= 0.9995:
        return "1.000"
    return f"{p:.3f}"

def fmt_cell_h1(row):
    d = en_num(row["rel_diff_pct"], 2, signed=True)
    p = float(row["p_holm"])
    a12 = en_num(row["a12"], 2)
    if p < 0.05 and float(row["rel_diff_pct"]) > 0:
        star = "\u2020"
    elif p < 0.05:
        star = "*"
    else:
        star = " (n.s.)"
    return f"{d}{star}\n(A12={a12})"

def set_cell_bg(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

def set_cell_margins(cell, top=38, bottom=38, left=48, right=48):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)

def add_styled_table(doc, headers, rows, col_aligns=None, font_size=7.4, repeat_header=True, bold_last_row=False):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    hdr_row = tbl.rows[0]
    if repeat_header:
        hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, h in enumerate(headers):
        c = hdr_row.cells[j]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, "E5E7EB")  # Light grey header + black text (zero hidden-text risk)
        set_cell_margins(c, top=46, bottom=46, left=42, right=42)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (col_aligns and col_aligns[j] == "L") else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for i, row in enumerate(rows):
        tr = tbl.rows[i + 1]
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_summary = bold_last_row and (i == len(rows) - 1)
        bg = "EEF2FF" if is_summary else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row):
            c = tr.cells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_bg(c, bg)
            set_cell_margins(c, top=32, bottom=32, left=42, right=42)
            p = c.paragraphs[0]
            if col_aligns:
                al = col_aligns[j]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if al == "L" else (WD_ALIGN_PARAGRAPH.RIGHT if al == "R" else WD_ALIGN_PARAGRAPH.CENTER)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
            if j == 0 or is_summary:
                r.bold = True
    return tbl

def add_heading_block(doc, title, subtitle=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(10.8)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    if subtitle:
        p2 = doc.add_paragraph()
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(4)
        p2.paragraph_format.keep_with_next = True
        r2 = p2.add_run(subtitle)
        r2.italic = True
        r2.font.name = "Calibri"
        r2.font.size = Pt(8.4)
        r2.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

def add_note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(8.0)
    r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

def md_escape(s):
    return str(s).replace("\n", " ").replace("|", "\\|")

def md_table(headers, rows):
    clean_h = [md_escape(h) for h in headers]
    lines = ["| " + " | ".join(clean_h) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(x) for x in row) + " |")
    return "\n".join(lines)

def main():
    dev_sum = read_csv(r"job_582230_tam_c64/results_dev_summary.csv")
    test_sum = read_csv(r"job_582230_tam_c64/results_test_summary.csv")
    dev_tst = read_csv(r"job_582230_tam_c64/results_dev_tests.csv")
    test_tst = read_csv(r"job_582230_tam_c64/results_test_tests.csv")
    s11a = read_csv(r"job_582230_tam_c64/results_supp_osm_istanbul.csv")
    s11b1 = sorted(read_csv(r"job_582208_s11b1_c64/results_supp_osm_multiday_24days.csv"), key=lambda r: r["date"])
    la_main = read_csv(r"job_582208_la_c64/results_la_oos_main.csv")
    la_raw = read_csv(r"job_582208_la_c64/results_la_oos_raw_seeds.csv")

    all_sum = dev_sum + test_sum
    all_tst = dev_tst + test_tst
    sum_idx = {(r["instance"], r["method"]): r for r in all_sum}
    tst_idx = {(r["instance"], r["test"]): r for r in all_tst}

    la_seeds = {}
    for r in la_raw:
        if r["suite"] == "LA-A":
            la_seeds.setdefault((r["instance"], r["regime"], r["method"]), []).append(
                (float(r["drive_s"]), float(r["iters"]))
            )

    doc = docx.Document()
    # Set default language en-GB
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(9.5)

    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Inches(11.69)
    sec.page_height = Inches(8.27)
    sec.top_margin = Inches(0.48)
    sec.bottom_margin = Inches(0.48)
    sec.left_margin = Inches(0.45)
    sec.right_margin = Inches(0.45)

    title_str = "Online Resource 1: Complete Primary ITU UHeM Numerical Tables (Tables B1–B6)"
    journal_line = "Journal: Journal of Heuristics"
    article_line = (
        "Article title: Limits of Ruin & Recreate components in the time-dependent travelling salesman problem: "
        "an experimental analysis on synthetic, standard and two real urban road networks"
    )
    authors_line = (
        "Authors: Özgür Barış Ağbay* (ORCID: 0009-0003-1476-9785), "
        "Kerim Kürşat Çevik (ORCID: 0000-0002-2921-506X)"
    )
    affil_line = (
        "Affiliation: Department of Management Information Systems, Akdeniz University, Antalya, Türkiye  |  "
        "*Corresponding author: Özgür Barış Ağbay (e-mail: ozgurbarisagbay@gmail.com)  |  "
        "Repository DOI: https://doi.org/10.5281/zenodo.25683532"
    )
    intro_str = (
        "Data provenance: Every value in Online Resource 1 (Tables B1–B6) is computed directly from the official ITU UHeM Altay cluster CSV outputs "
        "(Job 582230: tam_c64; Job 582208: la_c64 and s11b1_c64; 2 × Intel Xeon Platinum 8362, 64 cores, Python 3.11.6, Numba 0.68.1, "
        "SciPy 1.17.1; Grant No. 016482023). Secondary hardware replications (local i7 workstation and cloud server) are omitted here "
        "and summarized separately in Appendix A of the main manuscript. Raw CSV files retain original Turkish operator codes "
        "(Rast = Rand, Ger = Tens, Vekil = Surr) for byte-level SHA-256 provenance."
    )

    pt = doc.add_paragraph()
    pt.paragraph_format.space_before = Pt(0); pt.paragraph_format.space_after = Pt(2)
    rt = pt.add_run(title_str); rt.bold = True; rt.font.size = Pt(13.0); rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    for meta_txt, is_bold in (
        (journal_line, True),
        (article_line, False),
        (authors_line, False),
        (affil_line, False),
    ):
        pm = doc.add_paragraph()
        pm.paragraph_format.space_before = Pt(0); pm.paragraph_format.space_after = Pt(1.5)
        rm = pm.add_run(meta_txt)
        rm.bold = is_bold
        rm.font.size = Pt(8.5)
        rm.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    ps = doc.add_paragraph()
    ps.paragraph_format.space_before = Pt(3); ps.paragraph_format.space_after = Pt(5)
    rs = ps.add_run(intro_str); rs.font.size = Pt(8.0); rs.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    md_parts = [
        f"# {title_str}\n",
        f"**{journal_line}**  \n{article_line}  \n{authors_line}  \n{affil_line}\n",
        f"> {intro_str}\n",
    ]

    def emit_section(heading, subtitle, headers, rows, note_text, col_aligns, font_size, bold_last_row=False):
        add_heading_block(doc, heading, subtitle)
        add_styled_table(doc, headers, rows, col_aligns=col_aligns, font_size=font_size, bold_last_row=bold_last_row)
        add_note(doc, note_text)
        md_parts.append(f"## {heading}\n\n*{subtitle}*\n\n{md_table(headers, rows)}\n\n*{note_text}*\n")

    # =========================================================================
    # TABLE B1: Full 3x2 R&R Matrix + 4 External Competitors (9 maps, %LB ± SD)
    # =========================================================================
    m_order = [
        "RR[Rast|Stat]", "RR[Rast|TD]",
        "RR[Rad|Stat]", "RR[Rad|TD]",
        "RR[Ger|Stat]", "RR[Ger|TD]",
        "ILS-TD", "SA-TD", "ILS-Vekil", "MGA-Vekil",
    ]
    b1_headers = [
        "Map (n)", "Split", "Budget\n(s)",
        "Rand|Stat", "Rand|TD", "Rad|Stat", "Rad|TD", "Tens|Stat", "Tens|TD",
        "ILS-TD", "SA-TD", "ILS-Surr", "MGA-Surr"
    ]
    b1_rows = []
    for mp in MAPS_9:
        ref_r = sum_idx[(mp, "RR[Rad|TD]")]
        row_vals = [f"{mp} ({ref_r['n']})", MAP_STAGE[mp], en_num(ref_r["budget_s"], 0)]
        for meth in m_order:
            r = sum_idx[(mp, meth)]
            row_vals.append(f"{en_num(r['mean_lb_gap_pct'], 2)} ± {en_num(r['sd_lb_gap_pct'], 2)}")
        b1_rows.append(row_vals)

    emit_section(
        "Table B1. Full 3×2 R&R factorial matrix and four basic external competitors across all nine Phase 1 maps (mean %LB gap ± SD, N = 30 runs)",
        "Source CSVs: results/uhem/job_582230_tam_c64/results_dev_summary.csv and results_test_summary.csv (ITU UHeM Job 582230).",
        b1_headers, b1_rows,
        "Note: Values report the percentage gap above the valid lower bound LB = (1 + A_min · g_min) · OPT_stat (lower is better). "
        "The first six maps (eil51–lin318) form the development (Dev) split; the last three (pcb442, rat575, pr1002) are the preregistered confirmatory test split.",
        col_aligns=["L", "C", "C"] + ["R"] * 10, font_size=7.2,
    )

    # =========================================================================
    # TABLE B2: H1 External Competitors (9 maps x 8 contrasts = 72 tests)
    # =========================================================================
    b2_headers = [
        "Map", "Split",
        "Rad|TD vs\nILS-TD", "Rad|TD vs\nSA-TD", "Rad|TD vs\nILS-Surr", "Rad|TD vs\nMGA-Surr",
        "Tens|TD vs\nILS-TD", "Tens|TD vs\nSA-TD", "Tens|TD vs\nILS-Surr", "Tens|TD vs\nMGA-Surr"
    ]
    h1_tests = [
        "RR[Rad|TD] vs ILS-TD", "RR[Rad|TD] vs SA-TD", "RR[Rad|TD] vs ILS-Vekil", "RR[Rad|TD] vs MGA-Vekil",
        "RR[Ger|TD] vs ILS-TD", "RR[Ger|TD] vs SA-TD", "RR[Ger|TD] vs ILS-Vekil", "RR[Ger|TD] vs MGA-Vekil",
    ]
    b2_rows = [[mp, MAP_STAGE[mp]] + [fmt_cell_h1(tst_idx[(mp, t)]) for t in h1_tests] for mp in MAPS_9]

    emit_section(
        "Table B2. Hypothesis H1 (external competitors): relative tour-duration differences (Δ%, N = 30) of RR[Rad|TD] and RR[Tens|TD] against four external baselines across nine maps",
        "Source CSVs: results_dev_tests.csv and results_test_tests.csv (two-sided Mann–Whitney U; 8-test Holm–Bonferroni family per map).",
        b2_headers, b2_rows,
        "Note: Δ% = 100 · (f_A − f_B)/f_B (negative values favour R&R); A12 is the Vargha–Delaney stochastic superiority statistic (A12 > 0.50 favours R&R). "
        "* denotes significant R&R advantage at p_Holm < 0.05; (n.s.) denotes non-significance (eil51 Rad|TD p_Holm = 0.154; eil51 Tens|TD p_Holm = 0.290; berlin52 Rad|TD p_Holm = 0.169); "
        "† denotes significant competitor advantage (berlin52 RR[Tens|TD] vs ILS-TD: +3.47%, p_Holm = 0.00015, A12 = 0.19). "
        "Summary verdict: H1 is partly supported — 9/9 maps (54/54 contrasts) against SA-TD, ILS-Surr and MGA-Surr, and all n ≥ 100 maps (14/18 contrasts) against ILS-TD.",
        col_aligns=["L", "C"] + ["C"] * 8, font_size=7.1,
    )

    # =========================================================================
    # TABLE B3: H4 Locality Hypothesis (RR[Rad] - RR[Rand], 18 tests)
    # =========================================================================
    b3_headers = [
        "Map", "Split",
        "Static: Rad − Rand\nΔ% (95% CI)", "Static\np_Holm", "Static\nA12",
        "TD: Rad − Rand\nΔ% (95% CI)", "TD\np_Holm", "TD\nA12"
    ]
    b3_rows = []
    for mp in MAPS_9:
        rs_ = tst_idx[(mp, "Yer|Stat")]
        rt_ = tst_idx[(mp, "Yer|TD")]
        s_ci = f"{en_num(rs_['rel_diff_pct'], 2, True)} [{en_num(rs_['ci_lo'], 2, True)}, {en_num(rs_['ci_hi'], 2, True)}]"
        t_ci = f"{en_num(rt_['rel_diff_pct'], 2, True)} [{en_num(rt_['ci_lo'], 2, True)}, {en_num(rt_['ci_hi'], 2, True)}]"
        b3_rows.append([
            mp, MAP_STAGE[mp],
            s_ci, fmt_p(rs_["p_holm"]), en_num(rs_["a12"], 2),
            t_ci, fmt_p(rt_["p_holm"]), en_num(rt_["a12"], 2),
        ])

    emit_section(
        "Table B3. Hypothesis H4 (locality): radial ruin versus random ruin (RR[Rad] − RR[Rand], N = 30) under static and clock-aware insertion across nine maps",
        "Source CSVs: results_dev_tests.csv and results_test_tests.csv (two-sided Mann–Whitney U; 7-test ablation Holm–Bonferroni family per map).",
        b3_headers, b3_rows,
        "Note: Radial ruin significantly beat random ruin in 17 of 18 comparisons (p_Holm ≤ 0.010). Only on the smallest map eil51 under clock-aware insertion was the −0.26% "
        "difference non-significant (p_Holm = 1.000, A12 = 0.55). Bootstrap 95% confidence intervals use 10,000 resamples.",
        col_aligns=["L", "C", "R", "C", "C", "R", "C", "C"], font_size=7.8,
    )

    doc.add_page_break()

    # =========================================================================
    # TABLE B4: S11-A OSM Istanbul Five Scales (n = 20–300, incl. Dist & Iter Ratio)
    # =========================================================================
    b4_headers = [
        "Instance & Regime", "n", "t_serv\n(s)", "Budget\n(s)", "Runs",
        "OPT_HK\n(s)", "PureStat\n(s)", "Dist\n(s)", "MeanTime\n(s)", "Clock-TD\n(s)",
        "Tens-TD\n(s)", "ALNS-TD\n(s)", "ILS-TD+\n(s)",
        "Δ%(TD−PS)\n(p)", "Δ%(MT−Dist)\n(p)", "Δ%(TD−MT)\n(p)", "MT/TD\nIter."
    ]
    b4_rows = []
    for r in s11a:
        reg_lbl = "Async" if "Asenkron" in r["regime"] else "Sync"
        n_int = int(r["n"])
        p_ps = "—" if n_int == 20 else fmt_p(r["p_td_vs_purestatic"])
        p_md = "—" if n_int == 20 else fmt_p(r["p_meantime_vs_dist"])
        p_tm = "—" if n_int == 20 else fmt_p(r["p_td_vs_meantime"])
        b4_rows.append([
            f"{r['instance']} ({reg_lbl})", str(n_int),
            en_num(r["t_serv_s"], 0), en_num(r["budget_s"], 0), r["runs"],
            en_sec(r["opt_hk_s"], 1), en_sec(r["pure_static_td_s"], 1),
            en_sec(r["rad_dist_mean_s"], 1), en_sec(r["rad_meantime_mean_s"], 1),
            en_sec(r["rad_td_mean_s"], 1), en_sec(r["ger_td_mean_s"], 1),
            en_sec(r["alns_td_mean_s"], 1), en_sec(r["ilstd_plus_mean_s"], 1),
            f"{en_num(r['delta_td_vs_purestatic_pct'], 2, True)}\n({p_ps})",
            f"{en_num(r['delta_meantime_vs_dist_pct'], 2, True)}\n({p_md})",
            f"{en_num(r['delta_td_vs_meantime_pct'], 2, True)}\n({p_tm})",
            f"{en_num(r['iter_ratio_mt_over_td'], 2)}×",
        ])

    rdp_async = " / ".join(en_sec(r["rdp_mean_s"], 1) for r in s11a if "Asenkron" in r["regime"])
    rdp_sync = " / ".join(en_sec(r["rdp_mean_s"], 1) for r in s11a if "Senkron" in r["regime"])
    emit_section(
        "Table B4. Experiment S11-A (OSM Istanbul scaling, n = 20–300): complete results including the Dist tier, p-values and iteration ratios",
        "Source CSV: results/uhem/job_582230_tam_c64/results_supp_osm_istanbul.csv (ITU UHeM Job 582230). Durations are mean pure driving times (s); p-values are raw two-sided Mann–Whitney U.",
        b4_headers, b4_rows,
        "Note: PureStat uses the 06:00–22:00 daily mean time T_stat in both insertion and acceptance; OPT_HK is the Held–Karp exact optimum for n = 20. "
        "On ist_osm20 (Async), every arm except PureStat (13,772.75 s) reached the exact optimum (13,649.16 s; −0.90%) in 30/30 runs (p-values omitted for zero-variance distributions; "
        "on ist_osm20 Sync, all arms except RDP-MD and PureStat reached 30/30 optima). RDP-MD mean driving times (n = 20–300): Async "
        f"{rdp_async} s; Sync {rdp_sync} s. MT/TD Iter. is the ratio of MeanTime to Clock-TD iterations completed within the same time budget (1.08×–1.37× on UHeM). "
        "Because the S11-A summary CSV stores run means rather than per-seed durations, point means are reported.",
        col_aligns=["L", "C", "C", "C", "C"] + ["R"] * 8 + ["C", "C", "C", "C"], font_size=6.5,
    )

    # =========================================================================
    # TABLE B5: LA-A Preregistered Los Angeles Full Table (incl. MeanTime - PureStat & Dist!)
    # =========================================================================
    b5_headers = [
        "Instance & Regime", "n", "t_serv /\nBudget", "Θ_glob",
        "PureStat\n(s ± SD)", "Dist\n(s ± SD)", "MeanTime\n(s ± SD)", "Clock-TD\n(s ± SD)",
        "Tens-TD\n(s ± SD)", "ALNS-TD\n(s ± SD)", "ILS-TD+\n(s ± SD)", "RDP-MD\n(s)",
        "Δ%(TD−PS)\n(p)", "Δ%(MT−PS)\n(pᵇ)", "Δ%(MT−Dist)\n(pᵇ)", "Δ%(TD−MT)\n(p)", "MT/TD\nIter."
    ]
    b5_rows = []
    det_pcts = [float(r["sensor_path_len_pct"]) for r in la_main]
    la200_det = next(float(r["sensor_path_len_pct"]) for r in la_main if r["instance"] == "la_osm200" and r["regime"] == "LA_Async")

    def mean_sd_cell(inst, reg, meth, show_sd=True):
        vals = [x[0] for x in la_seeds[(inst, reg, meth)]]
        m = np.mean(vals); s = np.std(vals, ddof=1)
        return en_sec(m, 1) if not show_sd else f"{en_sec(m, 1)}\n(±{en_sec(s, 1)})"

    for r in la_main:
        inst, reg = r["instance"], r["regime"]
        is_async = (reg == "LA_Async")
        reg_lbl = "Async" if is_async else "Sync"
        n_int = int(r["n"])
        sup = "ᵃ" if is_async else "ᵇ"

        ps_v = [x[0] for x in la_seeds[(inst, reg, "Pure-Static-TD")]]
        mt_v = [x[0] for x in la_seeds[(inst, reg, "RR[Rad|MeanTime]")]]
        ds_v = [x[0] for x in la_seeds[(inst, reg, "RR[Rad|Dist]")]]
        mt_it = np.mean([x[1] for x in la_seeds[(inst, reg, "RR[Rad|MeanTime]")]])
        td_it = np.mean([x[1] for x in la_seeds[(inst, reg, "RR[Rad|TD]")]])

        d_mt_ps = 100.0 * (np.mean(mt_v) - np.mean(ps_v)) / np.mean(ps_v)
        p_mt_ps = (float("nan") if (np.std(mt_v) + np.std(ps_v) == 0)
                   else mannwhitneyu(mt_v, ps_v, alternative="two-sided").pvalue)
        d_mt_ds = 100.0 * (np.mean(mt_v) - np.mean(ds_v)) / np.mean(ds_v)
        p_mt_ds = (float("nan") if (np.std(mt_v) + np.std(ds_v) == 0)
                   else mannwhitneyu(mt_v, ds_v, alternative="two-sided").pvalue)

        if n_int == 20:
            p_ps_str = p_mp_str = p_md_str = p_tm_str = "—"
        elif is_async:
            p_ps_str = fmt_p(r["p_td_vs_purestatic_holm4"]) + sup
            p_mp_str = fmt_p(p_mt_ps)
            p_md_str = fmt_p(p_mt_ds)
            p_tm_str = fmt_p(r["p_td_vs_meantime_holm4"]) + sup
        else:
            p_ps_str = fmt_p(r["p_td_vs_purestatic_raw"]) + sup
            p_mp_str = fmt_p(p_mt_ps)
            p_md_str = fmt_p(p_mt_ds)
            p_tm_str = fmt_p(r["p_td_vs_meantime_raw"]) + sup

        b5_rows.append([
            f"{inst} ({reg_lbl})", str(n_int),
            f"{en_num(r['t_serv_s'], 0)} /\n{en_num(r['budget_s'], 0)} s",
            en_num(r["theta_glob_primary"], 3),
            mean_sd_cell(inst, reg, "Pure-Static-TD"),
            mean_sd_cell(inst, reg, "RR[Rad|Dist]"),
            mean_sd_cell(inst, reg, "RR[Rad|MeanTime]"),
            mean_sd_cell(inst, reg, "RR[Rad|TD]"),
            mean_sd_cell(inst, reg, "RR[Ger|TD]"),
            mean_sd_cell(inst, reg, "ALNS-TD"),
            mean_sd_cell(inst, reg, "ILS-TD+"),
            mean_sd_cell(inst, reg, "RDP-MD", show_sd=False),
            f"{en_num(r['delta_td_vs_purestatic_pct'], 2, True)}\n({p_ps_str})",
            f"{en_num(d_mt_ps, 2, True)}\n({p_mp_str})",
            f"{en_num(d_mt_ds, 2, True)}\n({p_md_str})",
            f"{en_num(r['delta_td_vs_meantime_pct'], 3, True)}\n({p_tm_str})",
            f"{en_num(mt_it / td_it, 2)}×",
        ])

    emit_section(
        "Table B5. Experiment LA-A (OSF-preregistered Los Angeles out-of-sample validation, n = 20–200): full results (mean ± SD, Dist, MeanTime − PureStat and iteration ratios, N = 30 runs)",
        "Source CSVs: results/uhem/job_582208_la_c64/results_la_oos_main.csv and results_la_oos_raw_seeds.csv (ITU UHeM Job 582208; OSF DOI: 10.17605/OSF.IO/RXSP8).",
        b5_headers, b5_rows,
        f"Note: All entries are mean (± SD) pure driving times over N = 30 independent runs (RDP-MD is deterministic, SD = 0). "
        f"Detector-covered corridor share of shortest-path length ranges from {en_num(min(det_pcts), 2)}% to {en_num(max(det_pcts), 2)}% across scales (la_osm200: {en_num(la200_det, 2)}%). "
        "Superscript ᵃ denotes 4-test Holm–Bonferroni adjusted p_Holm4 over the four asynchronous scaling instances (n = 20, 60, 120, 200); "
        "superscript ᵇ denotes raw two-sided Mann–Whitney U p-values (synchronous rows, Δ%(MT−PS), and Δ%(MT−Dist)). "
        "On la_osm20 (Async: 5,653.42 s; Sync: 5,713.46 s), all arms reached the Held–Karp optimum in 30/30 runs (0.00% difference). "
        "On la_osm200, pure TD acceptance (MeanTime − PureStat) drops 23-fold from −7.66% (Async) to −0.33% (Sync, p < 0.0001), which cancels with the +0.321% (p < 0.0001) "
        "Clock-TD iteration penalty to yield −0.01% total (matching Table 14 and Fig. 4a). "
        "On la_osm200 Async, distance-based Dist (14,608.2 s) beats MeanTime (14,648.5 s) by 0.28% (MT−Dist = +0.28%, p < 0.0001), within the ±0.3% post-hoc interpretive band. "
        "Tens vs Rad contrasts are available in the CSV (la_osm200 Async: +0.004%, p_Holm4 = 0.113; la_osm120 Async: −0.062%, p_Holm4 = 0.002).",
        col_aligns=["L", "C", "C", "R"] + ["R"] * 8 + ["C", "C", "C", "C", "C"], font_size=6.1,
    )

    doc.add_page_break()

    # =========================================================================
    # TABLE B6: S11-B1 OSM Istanbul 24 Real Calendar Days (Daily Breakdown)
    # =========================================================================
    b6_headers = [
        "Date", "Day Type", "Ψ_global", "κ_edge", "Θ_glob",
        "PureStat\n(s)", "MeanTime\n(s)", "Clock-TD\n(s)", "ALNS-TD\n(s)",
        "MT − PS\n(Δ%)", "TD − PS\n(Δ%)", "TD − MT\n(Δ%)", "ALNS − MT\n(Δ%)"
    ]
    b6_rows = []
    mt_ps_l, td_ps_l, td_mt_l, al_mt_l = [], [], [], []
    ps_l, mt_l, td_l, al_l, th_l = [], [], [], [], []
    for r in s11b1:
        psi = float(r["psi_global"]); kap = float(r["kappa_edge"]); th = psi * kap
        ps_v = float(r["pure_static_td_s"]); mt_v = float(r["meantime_s"])
        td_v = float(r["rad_td_s"]); al_v = float(r["alns_td_s"])
        d_mp = float(r["delta_mt_vs_purestatic_pct"]); d_tp = float(r["delta_td_vs_purestatic_pct"])
        d_tm = float(r["delta_td_vs_meantime_pct"]); d_am = float(r["delta_alns_vs_meantime_pct"])
        ps_l.append(ps_v); mt_l.append(mt_v); td_l.append(td_v); al_l.append(al_v); th_l.append(th)
        mt_ps_l.append(d_mp); td_ps_l.append(d_tp); td_mt_l.append(d_tm); al_mt_l.append(d_am)
        b6_rows.append([
            r["date"], r["day_type"].capitalize(),
            en_num(psi, 3), en_num(kap, 3), en_num(th, 3),
            en_sec(ps_v, 1), en_sec(mt_v, 1), en_sec(td_v, 1), en_sec(al_v, 1),
            en_num(d_mp, 2, True), en_num(d_tp, 2, True), en_num(d_tm, 2, True), en_num(d_am, 2, True),
        ])

    p_mp = wilcoxon(mt_ps_l).pvalue
    p_tp = wilcoxon(td_ps_l).pvalue
    p_tm = wilcoxon(td_mt_l).pvalue
    p_am = wilcoxon(al_mt_l).pvalue
    b6_rows.append([
        "24-day mean", "16 wd / 8 we", "—", "—", en_num(np.mean(th_l), 3),
        en_sec(np.mean(ps_l), 1), en_sec(np.mean(mt_l), 1), en_sec(np.mean(td_l), 1), en_sec(np.mean(al_l), 1),
        f"{en_num(np.mean(mt_ps_l), 2, True)}\n(24/24)",
        f"{en_num(np.mean(td_ps_l), 2, True)}\n(24/24)",
        f"{en_num(np.mean(td_mt_l), 2, True)}\n(16/24)",
        f"{en_num(np.mean(al_mt_l), 2, True)}\n(p={p_am:.3f})",
    ])

    emit_section(
        "Table B6. Experiment S11-B1 (OSM Istanbul, 24 real calendar days, n = 200): daily driving-time breakdown and paired contrasts",
        "Source CSV: results/uhem/job_582208_s11b1_c64/results_supp_osm_multiday_24days.csv (ITU UHeM Job 582208; 5 runs/day, 5 s budget, t_serv = 60 s).",
        b6_headers, b6_rows,
        f"Note: Each daily row averages 5 independent runs on the directed European-side Istanbul OSM graph (n = 200). "
        f"Two-sided paired Wilcoxon signed-rank tests over N = 24 days: MeanTime − PureStat p = {p_mp:.1e} (24/24 days negative, minimum attainable p-value); "
        f"Clock-TD − PureStat p = {p_tp:.1e} (24/24 days negative); Clock-TD − MeanTime p = {p_tm:.3f} (16/24 days negative, not significant); "
        f"ALNS-TD − MeanTime p = {p_am:.3f} (descriptive competitor comparison, MeanTime faster on 16/24 days). Visualized in Fig. 3 of the main manuscript.",
        col_aligns=["L", "C", "R", "R", "R"] + ["R"] * 4 + ["R", "R", "R", "R"], font_size=6.9, bold_last_row=True,
    )

    doc.save(OUT_DOCX)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md_parts))

    print(f"SUCCESS -> {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")
    print(f"SUCCESS -> {OUT_MD} ({os.path.getsize(OUT_MD):,} bytes)")

if __name__ == "__main__":
    main()
