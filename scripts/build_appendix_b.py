# -*- coding: utf-8 -*-
"""
Generates Appendix B (Ek B) supplementary tables exclusively from official
ITU UHeM Altay CSV outputs (Jobs 582208 & 582230).
Outputs both a formatted Word document (Ek_B_UHeM_Dokumleri.docx) and a
self-contained Markdown mirror (Ek_B_UHeM_Dokumleri.md) with escaped pipes
and full footnotes.
"""
import csv
import math
import os
import numpy as np
from scipy.stats import mannwhitneyu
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
OUT_DOCX = os.path.join(OUT_DIR, "Ek_B_UHeM_Dokumleri.docx")
OUT_MD = os.path.join(OUT_DIR, "Ek_B_UHeM_Dokumleri.md")

MAPS_9 = ["eil51", "berlin52", "kroA100", "ch150", "a280", "lin318", "pcb442", "rat575", "pr1002"]
MAP_STAGE = {m: ("Gel." if i < 6 else "Test") for i, m in enumerate(MAPS_9)}

def read_csv(rel_path):
    p = os.path.join(UHEM_DIR, rel_path)
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def tr_num(val, dec=2, signed=False):
    v = float(val)
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"{0.0:.{dec}f}".replace(".", ",")
    fmt = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return fmt.replace("-", "\u2212").replace(".", ",")

def tr_sec(val, dec=1):
    if val in (None, "", "nan"):
        return "—"
    v = float(val)
    s = f"{v:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")

def fmt_p(val):
    if val in (None, "", "nan"):
        return "—"
    p = float(val)
    if math.isnan(p):
        return "—"
    if p < 1e-4:
        return "<0,0001"
    if p < 1e-3:
        return f"{p:.4f}".replace(".", ",")
    if p >= 0.9995:
        return "1,000"
    return f"{p:.3f}".replace(".", ",")

def fmt_cell_h1(row):
    d = tr_num(row["rel_diff_pct"], 2, signed=True)
    p = float(row["p_holm"])
    a12 = tr_num(row["a12"], 2)
    if p < 0.05 and float(row["rel_diff_pct"]) > 0:
        star = "\u2020"
    elif p < 0.05:
        star = "*"
    else:
        star = " (ans.)"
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

def set_cell_margins(cell, top=42, bottom=42, left=55, right=55):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)

def add_styled_table(doc, headers, rows, col_aligns=None, font_size=7.6, repeat_header=True):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    hdr_row = tbl.rows[0]
    if repeat_header:
        hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, h in enumerate(headers):
        c = hdr_row.cells[j]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, "1E3A5F")
        set_cell_margins(c, top=50, bottom=50, left=48, right=48)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (col_aligns and col_aligns[j] == "L") else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        tr = tbl.rows[i + 1]
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            c = tr.cells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_bg(c, bg)
            set_cell_margins(c, top=36, bottom=36, left=48, right=48)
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
            if j == 0:
                r.bold = True
    return tbl

def add_heading_block(doc, title, subtitle=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(11.2)
    r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
    if subtitle:
        p2 = doc.add_paragraph()
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(4)
        p2.paragraph_format.keep_with_next = True
        r2 = p2.add_run(subtitle)
        r2.italic = True
        r2.font.name = "Calibri"
        r2.font.size = Pt(8.6)
        r2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

def add_note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(8.1)
    r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

def md_escape(s):
    # Escape pipes so GFM Markdown tables never split on RR[Rad|TD] etc.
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
    la_main = read_csv(r"job_582208_la_c64/results_la_oos_main.csv")
    la_raw = read_csv(r"job_582208_la_c64/results_la_oos_raw_seeds.csv")

    all_sum = dev_sum + test_sum
    all_tst = dev_tst + test_tst
    sum_idx = {(r["instance"], r["method"]): r for r in all_sum}
    tst_idx = {(r["instance"], r["test"]): r for r in all_tst}

    # Index LA raw seeds by (instance, regime, method)
    la_seeds = {}
    for r in la_raw:
        if r["suite"] == "LA-A":
            la_seeds.setdefault((r["instance"], r["regime"], r["method"]), []).append(
                (float(r["drive_s"]), float(r["iters"]))
            )

    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Inches(11.69)
    sec.page_height = Inches(8.27)
    sec.top_margin = Inches(0.50)
    sec.bottom_margin = Inches(0.50)
    sec.left_margin = Inches(0.48)
    sec.right_margin = Inches(0.48)

    title_str = "Ek B. Birincil İTÜ UHeM Tam Sayısal Dökümleri (Tam 3×2 Matris, H1, H4, S11-A ve LA-A)"
    intro_str = (
        "Kaynak: Yalnız İTÜ UHeM Altay kümesi resmî CSV çıktıları (İş 582230: tam_c64; İş 582208: la_c64; "
        "2 × Intel Xeon Platinum 8362, 64 çekirdek, Python 3.11.6, Numba 0.68.1, SciPy 1.17.1; Proje No: 016482023). "
        "Yerel iş istasyonu (i7) ve bulut (E5) koşuları bu ekte yer almaz (yalnızca Ek A üç makine karşılaştırmasında kullanılır)."
    )

    pt = doc.add_paragraph()
    pt.paragraph_format.space_before = Pt(0)
    pt.paragraph_format.space_after = Pt(3)
    rt = pt.add_run(title_str)
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(13.8)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    ps = doc.add_paragraph()
    ps.paragraph_format.space_before = Pt(0)
    ps.paragraph_format.space_after = Pt(7)
    rs = ps.add_run(intro_str)
    rs.font.name = "Calibri"
    rs.font.size = Pt(8.6)
    rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    md_parts = [f"# {title_str}\n", f"> {intro_str}\n"]

    def emit_section(heading, subtitle, headers, rows, note_text, col_aligns, font_size):
        add_heading_block(doc, heading, subtitle)
        add_styled_table(doc, headers, rows, col_aligns=col_aligns, font_size=font_size)
        add_note(doc, note_text)
        md_parts.append(f"## {heading}\n\n*{subtitle}*\n\n{md_table(headers, rows)}\n\n*{note_text}*\n")

    # =========================================================================
    # TABLO B1: Tam 3x2 Matrisi + 4 Dış Rakip (9 Harita, Ortalama %LB ± SS)
    # =========================================================================
    m_order = [
        "RR[Rast|Stat]", "RR[Rast|TD]",
        "RR[Rad|Stat]", "RR[Rad|TD]",
        "RR[Ger|Stat]", "RR[Ger|TD]",
        "ILS-TD", "SA-TD", "ILS-Vekil", "MGA-Vekil",
    ]
    b1_headers = [
        "Harita (n)", "Küme", "Bütçe\n(sn)",
        "Rast|Stat", "Rast|TD", "Rad|Stat", "Rad|TD", "Ger|Stat", "Ger|TD",
        "ILS-TD", "SA-TD", "ILS-Vekil", "MGA-Vekil"
    ]
    b1_rows = []
    for mp in MAPS_9:
        ref_r = sum_idx[(mp, "RR[Rad|TD]")]
        row_vals = [f"{mp} ({ref_r['n']})", MAP_STAGE[mp], tr_num(ref_r["budget_s"], 0)]
        for meth in m_order:
            r = sum_idx[(mp, meth)]
            row_vals.append(f"{tr_num(r['mean_lb_gap_pct'], 2)} ± {tr_num(r['sd_lb_gap_pct'], 2)}")
        b1_rows.append(row_vals)

    emit_section(
        "Tablo B1. Faz 1 dokuz haritada tam 3×2 R&R matrisi ve dört temel dış rakibin ortalama %LB sapması (ortalama ± SS, N = 30 koşu)",
        "Kaynak CSV: tam_c64/results_dev_summary.csv ve tam_c64/results_test_summary.csv (İTÜ UHeM İş 582230).",
        b1_headers, b1_rows,
        "Not: Değerler alt sınır LB = (1 + A_min·g_min)·OPT_stat üzerindeki yüzde sapmadır (küçük değer daha iyidir). "
        "İlk altı harita (eil51–lin318) geliştirme (Gel.), son üç harita (pcb442, rat575, pr1002) doğrulayıcı test alt kümesidir. "
        "İngilizce eşlemeler: Rast = Rand, Ger = Tens, Vekil = Surr.",
        col_aligns=["L", "C", "C"] + ["R"] * 10, font_size=7.3,
    )

    # =========================================================================
    # TABLO B2: H1 — Dış Rakipler Karşılaştırması (9 Harita × 8 Test = 72 Test)
    # =========================================================================
    b2_headers = [
        "Harita", "Küme",
        "Rad|TD vs\nILS-TD", "Rad|TD vs\nSA-TD", "Rad|TD vs\nILS-Vekil", "Rad|TD vs\nMGA-Vekil",
        "Ger|TD vs\nILS-TD", "Ger|TD vs\nSA-TD", "Ger|TD vs\nILS-Vekil", "Ger|TD vs\nMGA-Vekil"
    ]
    h1_tests = [
        "RR[Rad|TD] vs ILS-TD", "RR[Rad|TD] vs SA-TD", "RR[Rad|TD] vs ILS-Vekil", "RR[Rad|TD] vs MGA-Vekil",
        "RR[Ger|TD] vs ILS-TD", "RR[Ger|TD] vs SA-TD", "RR[Ger|TD] vs ILS-Vekil", "RR[Ger|TD] vs MGA-Vekil",
    ]
    b2_rows = [[mp, MAP_STAGE[mp]] + [fmt_cell_h1(tst_idx[(mp, t)]) for t in h1_tests] for mp in MAPS_9]

    emit_section(
        "Tablo B2. H1 dış rakipler karşılaştırması — dokuz haritada RR[Rad|TD] ve RR[Ger|TD] kollarının dört dış rakibe göre göreli farkı (Δ%, N = 30)",
        "Kaynak CSV: tam_c64/results_dev_tests.csv ve tam_c64/results_test_tests.csv (iki yönlü Mann–Whitney U; harita başına 8 testlik dis-rakip(8) Holm-Bonferroni ailesi).",
        b2_headers, b2_rows,
        "Not: Δ% = 100·(f_A − f_B)/f_B (negatif değer R&R lehinedir); A12 Vargha–Delaney ortak dil etki büyüklüğüdür (A12 > 0,50 R&R lehinedir). "
        "* işareti p_Holm < 0,05 düzeyinde R&R lehine anlamlı üstünlüğü; (ans.) anlamlı fark olmadığını (eil51 Rad|TD p_Holm = 0,154; eil51 Ger|TD p_Holm = 0,290; berlin52 Rad|TD p_Holm = 0,169); "
        "† işareti ise rakip lehine anlamlı farkı gösterir (berlin52 RR[Ger|TD] vs ILS-TD: +%3,47, p_Holm = 0,00015, A12 = 0,19). "
        "Özet hüküm: H1 kısmen desteklendi — üç sade rakip (SA-TD, ILS-Vekil, MGA-Vekil) karşısında 9/9 (54/54 karşılaştırma), temel ILS-TD karşısında n ≥ 100 haritalarda (14/18 karşılaştırma) anlamlı üstünlük.",
        col_aligns=["L", "C"] + ["C"] * 8, font_size=7.2,
    )

    # =========================================================================
    # TABLO B3: H4 — Yerellik Etkisi (RR[Rad] − RR[Rast], 18 Test)
    # =========================================================================
    b3_headers = [
        "Harita", "Küme",
        "Statik: Rad − Rast\nΔ% (%95 GA)", "Statik\np_Holm", "Statik\nA12",
        "TD: Rad − Rast\nΔ% (%95 GA)", "TD\np_Holm", "TD\nA12"
    ]
    b3_rows = []
    for mp in MAPS_9:
        rs_ = tst_idx[(mp, "Yer|Stat")]
        rt_ = tst_idx[(mp, "Yer|TD")]
        s_ci = f"{tr_num(rs_['rel_diff_pct'], 2, True)} [{tr_num(rs_['ci_lo'], 2, True)}; {tr_num(rs_['ci_hi'], 2, True)}]"
        t_ci = f"{tr_num(rt_['rel_diff_pct'], 2, True)} [{tr_num(rt_['ci_lo'], 2, True)}; {tr_num(rt_['ci_hi'], 2, True)}]"
        b3_rows.append([
            mp, MAP_STAGE[mp],
            s_ci, fmt_p(rs_["p_holm"]), tr_num(rs_["a12"], 2),
            t_ci, fmt_p(rt_["p_holm"]), tr_num(rt_["a12"], 2),
        ])

    emit_section(
        "Tablo B3. H4 yerellik hipotezi — dokuz haritada statik ve zamana bağlı ekleme altında radyal yıkımın rastgele yıkıma göre farkı (RR[Rad] − RR[Rast], N = 30)",
        "Kaynak CSV: tam_c64/results_dev_tests.csv ve tam_c64/results_test_tests.csv (iki yönlü Mann–Whitney U; harita başına 7 testlik ablasyon(7) Holm-Bonferroni ailesi).",
        b3_headers, b3_rows,
        "Not: 18 karşılaştırmanın 17'sinde radyal yıkım rastgele yıkımı istatistiksel olarak anlamlı biçimde geçti (p_Holm < 0,01). "
        "Yalnızca en küçük harita eil51'de zamana bağlı ekleme altındaki −%0,26 fark anlamsız kaldı (p_Holm = 1,000, A12 = 0,55). "
        "Güven aralıkları (%95 GA) 10.000 tekrarlı bootstrap ile hesaplanmıştır.",
        col_aligns=["L", "C", "R", "C", "C", "R", "C", "C"], font_size=7.9,
    )

    doc.add_page_break()

    # =========================================================================
    # TABLO B4: S11-A — OSM İstanbul 5 Ölçek Tam Dökümü (Dist & p_MT_Dist dâhil)
    # =========================================================================
    b4_headers = [
        "Örnek & Rejim", "n", "t_serv\n(sn)", "Bütçe\n(sn)", "Koşu",
        "OPT_HK\n(sn)", "PureStat\n(sn)", "Dist\n(sn)", "MeanTime\n(sn)", "Clock-TD\n(sn)",
        "Ger-TD\n(sn)", "ALNS-TD\n(sn)", "ILS-TD+\n(sn)",
        "Δ%(TD−PS)\n(p)", "Δ%(MT−Dist)\n(p)", "Δ%(TD−MT)\n(p)", "MT/TD\nİter."
    ]
    b4_rows = []
    for r in s11a:
        reg_lbl = "Asenkron" if "Asenkron" in r["regime"] else "Senkron"
        n_int = int(r["n"])
        p_ps = "—" if n_int == 20 else fmt_p(r["p_td_vs_purestatic"])
        p_md = "—" if n_int == 20 else fmt_p(r["p_meantime_vs_dist"])
        p_tm = "—" if n_int == 20 else fmt_p(r["p_td_vs_meantime"])
        b4_rows.append([
            f"{r['instance']} ({reg_lbl})", str(n_int),
            tr_num(r["t_serv_s"], 0), tr_num(r["budget_s"], 0), r["runs"],
            tr_sec(r["opt_hk_s"], 1), tr_sec(r["pure_static_td_s"], 1),
            tr_sec(r["rad_dist_mean_s"], 1), tr_sec(r["rad_meantime_mean_s"], 1),
            tr_sec(r["rad_td_mean_s"], 1), tr_sec(r["ger_td_mean_s"], 1),
            tr_sec(r["alns_td_mean_s"], 1), tr_sec(r["ilstd_plus_mean_s"], 1),
            f"{tr_num(r['delta_td_vs_purestatic_pct'], 2, True)}\n({p_ps})",
            f"{tr_num(r['delta_meantime_vs_dist_pct'], 2, True)}\n({p_md})",
            f"{tr_num(r['delta_td_vs_meantime_pct'], 2, True)}\n({p_tm})",
            f"{tr_num(r['iter_ratio_mt_over_td'], 2)}×",
        ])

    rdp_async = " / ".join(tr_sec(r["rdp_mean_s"], 1) for r in s11a if "Asenkron" in r["regime"])
    rdp_sync = " / ".join(tr_sec(r["rdp_mean_s"], 1) for r in s11a if "Senkron" in r["regime"])
    emit_section(
        "Tablo B4. S11-A — OSM İstanbul beş ölçek (n = 20–300) tam dökümü, Dist kademesi, p değerleri ve iterasyon oranları dâhil",
        "Kaynak CSV: tam_c64/results_supp_osm_istanbul.csv (İTÜ UHeM İş 582230). Süreler ortalama saf sürüş süresidir (sn); p değerleri ham iki yönlü Mann–Whitney U testindendir.",
        b4_headers, b4_rows,
        "Not: PureStat hem eklemede hem kabulde 06:00–22:00 günlük ortalama geçiş süresini (T_stat) kullanır; OPT_HK yalnız n = 20 için Held-Karp kesin optimumudur. "
        "ist_osm20 Asenkron örneğinde saf statik taban (13.772,75 sn) dışındaki bütün kollar 30/30 kesin optimumu (13.649,16 sn; fark −%0,90) bulmuştur "
        "(sabit dağılımlar nedeniyle n = 20 için p değeri verilmemiştir; Senkron kontrolde de RDP-MD ve PureStat dışındaki tüm kollar 30/30 optimuma ulaşmıştır). "
        f"RDP-MD ortalama süreleri (n = 20..300) Asenkron sırayla {rdp_async} sn; Senkron sırayla {rdp_sync} sn'dir. "
        "MT/TD İter. sütunu aynı süre bütçesinde MeanTime'ın Clock-TD'ye göre yaptığı iterasyon çarpanını gösterir (UHeM: 1,08×–1,37×). "
        "(Not: S11-A özet CSV'si koşu bazlı ham süre saklamadığından bu tabloda nokta ortalamaları raporlanmıştır.)",
        col_aligns=["L", "C", "C", "C", "C"] + ["R"] * 8 + ["C", "C", "C", "C"], font_size=6.6,
    )

    # =========================================================================
    # TABLO B5: LA-A — Ön Kayıtlı Los Angeles Tam Tablosu (Ortalama ± SS, Dist, MT-Dist, İter.)
    # =========================================================================
    b5_headers = [
        "Örnek & Rejim", "n", "t_serv /\nBütçe", "Θ_glob",
        "PureStat\n(sn ± SS)", "Dist\n(sn ± SS)", "MeanTime\n(sn ± SS)", "Clock-TD\n(sn ± SS)",
        "Ger-TD\n(sn ± SS)", "ALNS-TD\n(sn ± SS)", "ILS-TD+\n(sn ± SS)", "RDP-MD\n(sn)",
        "Δ%(TD−PS)\n(p)", "Δ%(MT−Dist)\n(pᵇ)", "Δ%(TD−MT)\n(p)", "MT/TD\nİter."
    ]
    b5_rows = []
    det_pcts = [float(r["sensor_path_len_pct"]) for r in la_main]
    la200_det = next(float(r["sensor_path_len_pct"]) for r in la_main if r["instance"] == "la_osm200" and r["regime"] == "LA_Async")

    def mean_sd_cell(inst, reg, meth, show_sd=True):
        vals = [x[0] for x in la_seeds[(inst, reg, meth)]]
        m = np.mean(vals)
        s = np.std(vals, ddof=1)
        if not show_sd:
            return tr_sec(m, 1)
        return f"{tr_sec(m, 1)}\n(±{tr_sec(s, 1)})"

    for r in la_main:
        inst = r["instance"]
        reg = r["regime"]
        is_async = (reg == "LA_Async")
        reg_lbl = "Asenkron" if is_async else "Senkron"
        n_int = int(r["n"])
        sup = "ᵃ" if is_async else "ᵇ"

        # Compute MT-Dist and MT/TD iter ratio directly from raw seeds
        mt_v = [x[0] for x in la_seeds[(inst, reg, "RR[Rad|MeanTime]")]]
        ds_v = [x[0] for x in la_seeds[(inst, reg, "RR[Rad|Dist]")]]
        mt_it = np.mean([x[1] for x in la_seeds[(inst, reg, "RR[Rad|MeanTime]")]])
        td_it = np.mean([x[1] for x in la_seeds[(inst, reg, "RR[Rad|TD]")]])
        d_mt_ds = 100.0 * (np.mean(mt_v) - np.mean(ds_v)) / np.mean(ds_v)
        p_mt_ds = (float("nan") if (np.std(mt_v) + np.std(ds_v) == 0)
                   else mannwhitneyu(mt_v, ds_v, alternative="two-sided").pvalue)

        if n_int == 20:
            p_ps_str = "—"
            p_tm_str = "—"
            p_md_str = "—"
        elif is_async:
            p_ps_str = fmt_p(r["p_td_vs_purestatic_holm4"]) + sup
            p_tm_str = fmt_p(r["p_td_vs_meantime_holm4"]) + sup
            p_md_str = fmt_p(p_mt_ds)
        else:
            p_ps_str = fmt_p(r["p_td_vs_purestatic_raw"]) + sup
            p_tm_str = fmt_p(r["p_td_vs_meantime_raw"]) + sup
            p_md_str = fmt_p(p_mt_ds)

        b5_rows.append([
            f"{inst} ({reg_lbl})", str(n_int),
            f"{tr_num(r['t_serv_s'], 0)} /\n{tr_num(r['budget_s'], 0)} sn",
            tr_num(r["theta_glob_primary"], 3),
            mean_sd_cell(inst, reg, "Pure-Static-TD"),
            mean_sd_cell(inst, reg, "RR[Rad|Dist]"),
            mean_sd_cell(inst, reg, "RR[Rad|MeanTime]"),
            mean_sd_cell(inst, reg, "RR[Rad|TD]"),
            mean_sd_cell(inst, reg, "RR[Ger|TD]"),
            mean_sd_cell(inst, reg, "ALNS-TD"),
            mean_sd_cell(inst, reg, "ILS-TD+"),
            mean_sd_cell(inst, reg, "RDP-MD", show_sd=False),
            f"{tr_num(r['delta_td_vs_purestatic_pct'], 2, True)}\n({p_ps_str})",
            f"{tr_num(d_mt_ds, 2, True)}\n({p_md_str})",
            f"{tr_num(r['delta_td_vs_meantime_pct'], 3, True)}\n({p_tm_str})",
            f"{tr_num(mt_it / td_it, 2)}×",
        ])

    # Compute exact la_osm200 Async & Sync MT - PureStat for transparent footnote
    la200_a_mt = np.mean([x[0] for x in la_seeds[("la_osm200", "LA_Async", "RR[Rad|MeanTime]")]])
    la200_a_ps = np.mean([x[0] for x in la_seeds[("la_osm200", "LA_Async", "Pure-Static-TD")]])
    la200_s_mt = np.mean([x[0] for x in la_seeds[("la_osm200", "LA_Sync_Control", "RR[Rad|MeanTime]")]])
    la200_s_ps = np.mean([x[0] for x in la_seeds[("la_osm200", "LA_Sync_Control", "Pure-Static-TD")]])
    d_la200_a = 100.0 * (la200_a_mt - la200_a_ps) / la200_a_ps
    d_la200_s = 100.0 * (la200_s_mt - la200_s_ps) / la200_s_ps

    emit_section(
        "Tablo B5. LA-A — OSF ön kayıtlı Los Angeles dış doğrulama tam tablosu (n = 20–200, ortalama ± SS, Dist, Δ%(MT−Dist) ve iterasyon oranları dâhil, N = 30 koşu)",
        "Kaynak CSV: la_c64/results_la_oos_main.csv ve la_c64/results_la_oos_raw_seeds.csv (İTÜ UHeM İş 582208; OSF DOI: 10.17605/OSF.IO/RXSP8).",
        b5_headers, b5_rows,
        f"Not: Tüm satırlar N = 30 bağımsız koşunun ortalama (± SS) saf sürüş süreleridir (RDP-MD deterministiktir, SS = 0). "
        f"Dedektörlü koridor rota uzunluğu payı ölçeğe göre %{tr_num(min(det_pcts), 2)}–%{tr_num(max(det_pcts), 2)} aralığındadır (la_osm200: %{tr_num(la200_det, 2)}). "
        "ᵃ üst indisi LA_Async satırlarında dört ölçeği (n = 20, 60, 120, 200) kapsayan Holm-Bonferroni düzeltmeli p_Holm4 değerini; "
        "ᵇ üst indisi ise LA_Sync_Control satırlarında ve Δ%(MT−Dist) sütununda ham iki yönlü Mann–Whitney U p değerini gösterir. "
        "la_osm20 örneklerinde bütün kollar 30/30 Held-Karp optimumuna (Asenkron: 5.653,42 sn; Senkron: 5.713,46 sn) ulaştığından kollar arası fark %0,00'dır. "
        f"la_osm200'de saf TD kabulü (MeanTime − PureStat) Asenkron düzende −%{tr_num(abs(d_la200_a), 2)}, Senkron kontrolde −%{tr_num(abs(d_la200_s), 2)} (p < 0,0001) iken "
        "Clock-TD − MeanTime (+%0,321, p < 0,0001) iterasyon cezasıyla birleşince toplam fark (Clock-TD − PureStat) −%0,01 düzeyinde sönümlenmiştir. "
        "Ayrıca la_osm200 Asenkron örneğinde mesafe tabanlı Dist (14.608,2 sn) MeanTime'ın (14.648,5 sn) +%0,28 (p < 0,0001) önünde kalmış olup fark ±%0,3 pratik eşdeğerlik bandı (sonradan tanımlanmış yorum eşiği) içindedir. "
        "Δ%(Ger−Rad) değerleri CSV'de mevcuttur (la_osm200 Asenkron: +%0,004, p_Holm4 = 0,113; la_osm120 Asenkron: −%0,062, p_Holm4 = 0,002).",
        col_aligns=["L", "C", "C", "R"] + ["R"] * 8 + ["C", "C", "C", "C"], font_size=6.3,
    )

    doc.save(OUT_DOCX)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md_parts))

    print(f"SUCCESS -> {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")
    print(f"SUCCESS -> {OUT_MD} ({os.path.getsize(OUT_MD):,} bytes)")

if __name__ == "__main__":
    main()
