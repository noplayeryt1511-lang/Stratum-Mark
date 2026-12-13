"""PDF rendering of an evidence report (reportlab, built-in Helvetica: Latin-1 text only)."""
from __future__ import annotations

import math

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

L = {
    "de": dict(title="Nachweis: Markierung KI-generierter Texte", sub="Stratum Mark - technischer Prüfbericht",
               general="Allgemein", created="Erstellt (UTC)", operator="Betreiber", system="System / Produkt",
               device="Gerät", model="Modell", file="Datei", name="Name", arch="Architektur", quant="Quantisierung",
               wm="Wasserzeichen", scheme="Verfahren",
               gumbel_desc="Gumbel-Max mit zwei Schlüsseln, verändert die Textverteilung nicht",
               weighted="Erkennung gewichtet mit den Token-Wahrscheinlichkeiten des Modells", key="Schlüssel-ID", fp="Schlüssel-Fingerprint",
               params="Parameter", det="Erkennung", thr="Schwelle", tfpr="Theoretische Falsch-Positiv-Rate",
               minok="Mindestanzahl bewerteter Tokens", res="Messergebnis", set_="Textmenge", n="Texte",
               rate="Erkennungsrate", ci="95%-KI", zmed="z (Median)", ins="unzureichend<br/>(&lt; 50 Tokens)",
               marked="Markierte Ausgaben", control="Kontrolltexte (unmarkiert)", tool="Werkzeug",
               toolhash="Werkzeug-Hash (SHA-256)", ver="Versionen", rhash="Berichts-Hash (SHA-256)",
               notes="Anmerkungen", legal="Hinweis", notmeas="nicht gemessen",
               coll="Erhebung", csrc="Quelle", cfiles="vorhandene Textdateien",
               cend="Live-Abfrage eines laufenden Systems", cep="Endpunkt (markiert)", cepc="Endpunkt (Kontrolle)",
               capi="Modellname der API", cprompts="Prompt-Satz", cparams="Abfrage", cwhen="Beginn (UTC)", deftemp="Temperatur wie im System eingestellt",
               ollama="Ollama-Modell",
               cprivacy="Die Antworten wurden nur im Arbeitsspeicher ausgewertet und nicht gespeichert.",
               desc=(
                   "Dieser Bericht hält fest, mit welchem Verfahren und welchen Parametern die Ausgaben des "
                   "genannten Modells markiert werden, und wie zuverlässig die Markierung auf einer Stichprobe "
                   "markierter Ausgaben und unmarkierter Kontrolltexte erkannt wurde. Die Erkennung nutzt nur den "
                   "Tokenizer des Modells und den Schlüssel; der geheime Schlüssel ist nicht Teil des Berichts.")),
    "en": dict(title="Evidence: marking of AI-generated text", sub="Stratum Mark - technical test report",
               general="General", created="Created (UTC)", operator="Operator", system="System / product",
               device="Device", model="Model", file="File", name="Name", arch="Architecture", quant="Quantization",
               wm="Watermark", scheme="Scheme",
               gumbel_desc="Gumbel-max with two keys, leaves the text distribution unchanged",
               weighted="detection weighted by the model's token probabilities", key="Key ID", fp="Key fingerprint", params="Parameters",
               det="Detection", thr="Threshold", tfpr="Theoretical false-positive rate",
               minok="Minimum scored tokens", res="Measured result", set_="Text set", n="Texts",
               rate="Detection rate", ci="95% CI", zmed="z (median)", ins="insufficient<br/>(&lt; 50 tokens)",
               marked="Marked outputs", control="Control texts (unmarked)", tool="Tool",
               toolhash="Tool hash (SHA-256)", ver="Versions", rhash="Report hash (SHA-256)", notes="Notes",
               legal="Notice", notmeas="not measured",
               coll="Collection", csrc="Source", cfiles="existing text files",
               cend="live queries to a running system", cep="Endpoint (marked)", cepc="Endpoint (control)",
               capi="API model name", cprompts="Prompt set", cparams="Request", cwhen="Started (UTC)", deftemp="temperature as configured in the system",
               ollama="Ollama model",
               cprivacy="The answers were evaluated in memory only and not stored.",
               desc=(
                   "This report records the scheme and parameters used to mark the outputs of the model below "
                   "and how reliably the mark was detected on a sample of marked outputs and unmarked control "
                   "texts. Detection uses only the model's tokenizer and the key; the secret key is not part of "
                   "this report.")),
}


def _pct(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f} %"


def _num(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def render_pdf(rep: dict, path: str, lang: str = "de") -> None:
    t = L[lang]
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#555555"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4,
                        keepWithNext=1)  # never leave a heading alone at the page end
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=t["title"], author="Stratum Mark")

    def kv(rows):
        tb = Table([[Paragraph(f"<b>{k}</b>", body), Paragraph(str(v), body)] for k, v in rows],
                   colWidths=[55 * mm, 119 * mm])
        tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 3)]))
        return tb

    m, w, d = rep["model"], rep["watermark"], rep["detection"]
    story = [Paragraph(t["title"], ss["Title"]), Paragraph(t["sub"], small), Spacer(1, 4 * mm),
             Paragraph(t["desc"], body), Spacer(1, 2 * mm)]
    story += [Paragraph(t["general"], h2), kv([(t["created"], rep["created_utc"]), (t["operator"], rep["operator"] or "-"),
                                               (t["system"], rep["system"] or "-"), (t["device"], rep["device"] or "-")])]
    story += [Paragraph(t["model"], h2), kv([(t["name"], m["name"] or "-"), (t["arch"], m["architecture"] or "-"),
                                             (t["quant"], m["quantization"] or "-")]
                                            + ([(t["ollama"], m["ollama_name"])] if m.get("ollama_name") else [])
                                            + [(t["file"], m["file"]), ("SHA-256", f"<font size=7>{m['sha256']}</font>")])]
    p = w["params"]
    if w["scheme"] == "gumbel":
        scheme_desc = f"gumbel v{w['version']} ({t['gumbel_desc']})"
        params_desc = f"alpha = {p['alpha']}, h = {p['h']}" + (f"; {t['weighted']}" if w.get("detection_weighted_by_model") else "")
    else:
        scheme_desc = f"{w['scheme']} v{w['version']} (Kirchenbauer et al. 2023, green list / red list)"
        params_desc = f"gamma = {p['gamma']}, delta = {p['delta']}, h = {p['h']}"
    story += [Paragraph(t["wm"], h2), kv([
        (t["scheme"], scheme_desc),
        (t["key"], w["key_id"]), (t["fp"], w["key_fingerprint"]),
        (t["params"], params_desc)])]
    story += [Paragraph(t["det"], h2), kv([(t["thr"], f"z >= {d['z_threshold']:g}"),
                                           (t["tfpr"], f"{d['theoretical_fpr']:.2e}"),
                                           (t["minok"], d["min_scored_tokens"])])]
    th = ParagraphStyle("th", parent=body, fontName="Helvetica-Bold", fontSize=8.5, leading=10, alignment=2)
    th_left = ParagraphStyle("thl", parent=th, alignment=0)
    hdr = [Paragraph(t["set_"], th_left)] + [Paragraph(t[k], th) for k in ("n", "rate", "ci", "zmed", "ins")]
    rows = [hdr]
    for label, s in ((t["marked"], d["marked"]), (t["control"], d["control"])):
        if not s["n_texts"]:
            rows.append([label, 0, t["notmeas"], "", "", ""])
            continue
        rows.append([label, s["n_texts"], _pct(s["rate"]), f"{_pct(s['rate_ci95'][0])} - {_pct(s['rate_ci95'][1])}",
                     _num(s["z_median"]), s["n_insufficient"]])
    tb = Table(rows, colWidths=[44 * mm, 14 * mm, 31 * mm, 34 * mm, 21 * mm, 30 * mm])
    tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                            ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dddddd")),
                            ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, 0), "BOTTOM")]))
    c = rep.get("collection") or {}
    if c.get("source") == "endpoint":
        mk = c["marked"]
        temp = t["deftemp"] if mk.get("temperature") is None else f"temperature {mk['temperature']:g}"
        crow = [(t["csrc"], t["cend"]), (t["cep"], mk["endpoint"]), (t["capi"], mk["api_model"]),
                (t["cprompts"], f"{c['prompt_set']}, {mk['n_prompts']} prompts, "
                                f"<font size=7>SHA-256 {c['prompt_set_sha256'][:16]}...</font>"),
                (t["cparams"], f"max_tokens {mk['max_tokens']}, {temp}"), (t["cwhen"], mk["started_utc"])]
        cc = c.get("control")
        if cc and cc.get("endpoint"):
            crow.append((t["cepc"], cc["endpoint"]))
        crow.append(("", t["cprivacy"]))
        story += [Paragraph(t["coll"], h2), kv(crow)]
    elif c.get("source") == "files":
        story += [Paragraph(t["coll"], h2), kv([(t["csrc"], t["cfiles"])])]
    story += [Paragraph(t["res"], h2), tb]
    tool = rep["tool"]
    story += [Paragraph(t["tool"], h2), kv([
        (t["toolhash"], f"<font size=7>{tool['sha256']}</font>"),
        (t["ver"], f"detector {tool['detector_version']}, evidence {tool['evidence_version']}, "
                   f"native {tool['native_lib'] or '-'}, Python {tool['python']}")])]
    if rep.get("notes"):
        story += [Paragraph(t["notes"], h2), Paragraph(rep["notes"], body)]
    story += [Paragraph(t["legal"], h2), Paragraph(rep["disclaimer"][lang], body), Spacer(1, 4 * mm),
              Paragraph(f"{t['rhash']}: {rep['report_sha256']}", small)]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(18 * mm, 10 * mm, f"Stratum Mark evidence - {rep['report_sha256'][:16]}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
