"""Generates a PDF risk report (top factor exposures, concentration risk,
threshold breaches) via ReportLab. Designed to be invoked daily by the
APScheduler job in scheduler.py.
"""
import os
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                 TableStyle)

from factor_model import FACTOR_COLS, load_loadings
from risk_decomposition import build_demo_portfolio, decompose_risk

REPORT_DIR = os.path.join(os.path.dirname(__file__), "reports")

# Breach thresholds -- flagged in the report, not enforced/blocked anywhere.
MARKET_BETA_BREACH = 1.5
SECTOR_CONCENTRATION_BREACH = 0.30
HHI_BREACH = 0.10


def _breaches(decomp: dict, loadings) -> list[str]:
    breaches = []
    if decomp["top_sector_weight"] > SECTOR_CONCENTRATION_BREACH:
        breaches.append(f"Sector concentration breach: top sector at "
                         f"{decomp['top_sector_weight']:.1%} (limit {SECTOR_CONCENTRATION_BREACH:.0%})")
    if decomp["hhi"] > HHI_BREACH:
        breaches.append(f"Position concentration breach: HHI {decomp['hhi']:.4f} "
                         f"(limit {HHI_BREACH})")
    high_beta = loadings[loadings["beta_FF_Mkt-RF"].abs() > MARKET_BETA_BREACH]
    if len(high_beta):
        names = ", ".join(high_beta.index[:10])
        breaches.append(f"{len(high_beta)} names with |market beta| > {MARKET_BETA_BREACH}: {names}"
                         + (" ..." if len(high_beta) > 10 else ""))
    return breaches or ["No threshold breaches detected."]


def generate_report(weights: dict | None = None, out_path: str | None = None) -> str:
    weights = weights or build_demo_portfolio()
    decomp = decompose_risk(weights)
    loadings = load_loadings()

    os.makedirs(REPORT_DIR, exist_ok=True)
    out_path = out_path or os.path.join(
        REPORT_DIR, f"risk_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf")

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(out_path, pagesize=letter)
    elements = [
        Paragraph("Factor Risk Report", styles["Title"]),
        Paragraph(f"Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} "
                   f"&middot; {decomp['n_positions']} positions", styles["Normal"]),
        Spacer(1, 0.3 * inch),
        Paragraph("Portfolio Factor Exposures", styles["Heading2"]),
    ]

    beta_rows = [["Factor", "Portfolio Beta"]] + [
        [k.replace("FF_", ""), f"{v:.3f}"] for k, v in decomp["portfolio_betas"].items()
    ]
    elements.append(_styled_table(beta_rows))
    elements.append(Spacer(1, 0.25 * inch))

    elements.append(Paragraph("Risk Decomposition", styles["Heading2"]))
    risk_rows = [
        ["Metric", "Value"],
        ["Annualized volatility", f"{decomp['total_variance'] ** 0.5:.2%}"],
        ["Factor risk (% of variance)", f"{decomp['pct_factor']:.1%}"],
        ["Idiosyncratic risk (% of variance)", f"{decomp['pct_idio']:.1%}"],
        ["Concentration (HHI)", f"{decomp['hhi']:.4f}"],
        ["Top sector weight", f"{decomp['top_sector_weight']:.1%}"],
    ]
    elements.append(_styled_table(risk_rows))
    elements.append(Spacer(1, 0.25 * inch))

    elements.append(Paragraph("Sector Weights", styles["Heading2"]))
    sector_rows = [["Sector", "Weight"]] + [
        [k, f"{v:.1%}"] for k, v in decomp["sector_weights"].items()
    ]
    elements.append(_styled_table(sector_rows))
    elements.append(Spacer(1, 0.25 * inch))

    elements.append(Paragraph("Threshold Breaches", styles["Heading2"]))
    for b in _breaches(decomp, loadings):
        elements.append(Paragraph(f"&bull; {b}", styles["Normal"]))

    doc.build(elements)
    return out_path


def _styled_table(rows) -> Table:
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
    ]))
    return t


if __name__ == "__main__":
    path = generate_report()
    print(f"Report written to {path}")
