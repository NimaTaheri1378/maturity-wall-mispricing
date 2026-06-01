from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "paper"
REPORTS = ROOT / "reports"


INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
BLUE = colors.HexColor("#2f6f9f")
GREEN = colors.HexColor("#4f8a5b")
ORANGE = colors.HexColor("#b7791f")
LIGHT = colors.HexColor("#f4f6f8")


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if sum(len(w) for w in current) + len(current) + len(word) > width and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def _draw_text(c: canvas.Canvas, text: str, x: float, y: float, width_chars: int, size: int = 10, color=INK, leading: int | None = None) -> float:
    c.setFillColor(color)
    c.setFont("Helvetica", size)
    leading = leading or int(size * 1.35)
    for line in _wrap(text, width_chars):
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_header(c: canvas.Canvas, title: str, subtitle: str | None = None) -> None:
    w, h = c._pagesize
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(36, h - 42, title)
    if subtitle:
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 10)
        c.drawString(36, h - 60, subtitle)
    c.setStrokeColor(colors.HexColor("#d9e2ec"))
    c.line(36, h - 72, w - 36, h - 72)


def _draw_footer(c: canvas.Canvas, page: int) -> None:
    w, _ = c._pagesize
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8)
    c.drawString(36, 22, "maturity-wall-mispricing")
    c.drawRightString(w - 36, 22, str(page))


def _fit_image(c: canvas.Canvas, path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    if not path.exists():
        c.setFillColor(colors.HexColor("#fff5f5"))
        c.rect(x, y, max_w, max_h, fill=1, stroke=0)
        c.setFillColor(colors.red)
        c.setFont("Helvetica", 9)
        c.drawString(x + 8, y + max_h - 18, f"Missing figure: {path.name}")
        return
    img = ImageReader(str(path))
    iw, ih = img.getSize()
    scale = min(max_w / iw, max_h / ih)
    draw_w, draw_h = iw * scale, ih * scale
    c.drawImage(img, x + (max_w - draw_w) / 2, y + (max_h - draw_h) / 2, draw_w, draw_h, preserveAspectRatio=True, mask="auto")


def build_one_pager() -> Path:
    out = REPORTS / "hiring_quant_one_pager.pdf"
    c = canvas.Canvas(str(out), pagesize=LETTER)
    w, h = LETTER
    _draw_header(c, "Maturity Wall Mispricing", "Refinancing pressure, debt maturity walls, and U.S. equity returns")

    c.setFillColor(LIGHT)
    c.roundRect(34, 70, w - 68, h - 160, 8, fill=1, stroke=0)
    x0, y = 52, h - 100
    blocks = [
        ("Problem", "Markets may under-process scattered debt-stack information. Near-term maturity walls, weak liquidity, floating-rate exposure, and poor issuance access create refinancing fragility."),
        ("Data", "WRDS Capital IQ, DealScan, SDC, CRSP CIZ, Compustat, CCM, Fama-French, FRB rates, and IBES. Raw and processed licensed data stay out of Git."),
        ("Signal", "A firm-month debt ladder feeds a refinancing pressure score with conservative activation lags and standard equity controls."),
        ("Evidence", "The full run builds 971,530 firm-month observations. The broad refi-pressure composite is mixed, while the strengthened maturity-concentration layer has a rank-IC t-stat near -6.1 and positive net HHI variants."),
        ("Build", "Schema audit, restartable extraction, feature store, econometrics, ML, CUDA sequence model, cost-aware backtests, figures, docs, CI, and safety scans."),
    ]
    for title, text in blocks:
        c.setFillColor(BLUE)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(x0, y, title)
        y = _draw_text(c, text, x0, y - 16, 65, size=9, color=INK, leading=12) - 10

    _fit_image(c, FIG / "debt_ladder_heatmap.png", 345, 470, 215, 135)
    _fit_image(c, FIG / "strengthened_rank_ic.png", 345, 315, 215, 135)
    _fit_image(c, FIG / "strengthened_cumulative_returns.png", 345, 160, 215, 135)
    _draw_footer(c, 1)
    c.save()
    return out


def _slide(c: canvas.Canvas, page: int, title: str, claim: str, figures: list[str], note: str) -> None:
    w, h = landscape(LETTER)
    c.setPageSize((w, h))
    _draw_header(c, title)
    _draw_text(c, claim, 44, h - 98, 120, size=12, color=INK, leading=16)
    if len(figures) == 1:
        _fit_image(c, FIG / figures[0], 80, 98, w - 160, h - 230)
    else:
        box_w = (w - 120) / 2
        for i, fig in enumerate(figures[:2]):
            _fit_image(c, FIG / fig, 44 + i * (box_w + 32), 118, box_w, h - 260)
    c.setFillColor(colors.HexColor("#eef6ff"))
    c.roundRect(44, 48, w - 88, 34, 6, fill=1, stroke=0)
    _draw_text(c, note, 58, 67, 135, size=9, color=MUTED, leading=11)
    _draw_footer(c, page)
    c.showPage()


def build_deck() -> Path:
    out = REPORTS / "maturity_wall_demo_deck.pdf"
    c = canvas.Canvas(str(out), pagesize=landscape(LETTER))
    slides = [
        ("Maturity Wall Mispricing", "A point-in-time empirical finance build that asks whether refinancing fragility is priced in U.S. equities.", ["debt_ladder_heatmap.png"], "Start with the economic mechanism, not the model list."),
        ("Why This Is Not Another Generic Anomaly", "The signal is built from public but fragmented debt-stack information, then tested with conservative timing and claim discipline.", ["local_projection_event_study.png"], "Identification comes from predetermined debt schedules interacted with financing shocks."),
        ("Data And Timing", "The build links Capital IQ, DealScan, SDC, CRSP CIZ, Compustat, CCM, factors, macro rates, and IBES into a firm-month panel.", ["debt_ladder_heatmap.png"], "Timing audit passes for Compustat availability, debt filing lag, CCM links, and 2025 CIZ coverage."),
        ("Signal Construction", "The debt ladder is the proof object: buckets feed wall, concentration, floating-rate, secured-debt, and capacity features.", ["debt_ladder_heatmap.png", "double_sort_refi_spreads.png"], "The signal is structural first; ML comes after the feature engineering."),
        ("Econometric Evidence", "The empirical package includes decile sorts, Fama-MacBeth slopes, alphas, double sorts, bootstrap intervals, and FDR diagnostics.", ["strengthened_rank_ic.png", "strengthened_alpha_tstats.png"], "The lead result is the maturity-concentration fragility layer; the broad composite remains mixed."),
        ("Event-Time Validation", "Local projections compare low-pressure and high-pressure firms around credit-spread widening and rate-increase events.", ["local_projection_event_study.png"], "Use this slide to explain mechanism; do not call it causal proof."),
        ("ML Evidence", "ElasticNet, LightGBM, and a CUDA debt-ladder sequence model are benchmarked out of sample.", ["model_evaluation_rank_ic.png", "shap_beeswarm_summary.png"], "LightGBM ran with CPU fallback here; the sequence model used CUDA."),
        ("Explainability", "SHAP plots and a representative waterfall show which features drive the nonlinear predictions.", ["shap_importance.png", "firm_level_waterfall.png"], "Treat SHAP as model interpretation, not economic identification."),
        ("Trading Realism", "The strengthened equity portfolios are long low-fragility firms and short high-fragility firms, reported gross, net, turnover-aware, and capacity-aware.", ["strengthened_cumulative_returns.png", "strengthened_capacity_turnover.png"], "The best results are concentrated in HHI and financing-tightening variants."),
        ("What Was Built", "The repo includes schema maps, SQL templates, manifests, tests, docs, CI, figures, safety scans, a claim ledger, and a closeout audit.", ["fdr_signal_tests.png", "turnover_cost_frontier.png"], "End with engineering discipline and evidence-bound judgment."),
    ]
    for i, args in enumerate(slides, start=1):
        _slide(c, i, *args)
    c.save()
    return out


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    one = build_one_pager()
    deck = build_deck()
    print(f"wrote {one}")
    print(f"wrote {deck}")


if __name__ == "__main__":
    main()
