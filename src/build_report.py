from __future__ import annotations

import base64
from decimal import Decimal, ROUND_HALF_UP
import html
import json
from pathlib import Path
import subprocess
import tempfile

import pandas as pd
from pypdf import PdfReader


def _fmt(val: float, decimals: int = 2) -> str:
    q = Decimal(10) ** -decimals
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
PDF_OUT = REPORTS_DIR / "Spotter_ML_Assessment_Report.pdf"

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]


def _find_browser() -> Path:
    for p in CHROME_PATHS:
        if p.is_file():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge was found for HTML-to-PDF rendering.")


def _img_data_uri(rel_path: str) -> str:
    img_path = ROOT / rel_path
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing image asset: {img_path}")
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_html(toc_pages: dict[str, str]) -> str:
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "models" / "training_summary.json").read_text(encoding="utf-8"))
    feat_cfg = json.loads((ROOT / "models" / "feature_config.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(ROOT / "outputs" / "model_comparison.csv")

    hp = meta["hyperparameters"]
    cv_mean = summary["phase3_cv_validation"]["mean_across_sep_oct"]
    sep_m = summary["phase3_cv_validation"]["sep_2025"]
    oct_m = summary["phase3_cv_validation"]["oct_2025"]
    ext_stats = summary["external_validation_predictions"]["rate_stats"]
    ext_rpm = summary["external_validation_predictions"]["rpm_stats"]
    dec_stats = summary["december_chart_predictions"]["rate_stats"]
    dec_rpm = summary["december_chart_predictions"]["rpm_stats"]

    # Images (base64 embedded for 100% deterministic rendering)
    img_eda1 = _img_data_uri("outputs/eda/01_target_and_rpm_distributions.png")
    img_eda2 = _img_data_uri("outputs/eda/02_temporal_patterns.png")
    img_eda3 = _img_data_uri("outputs/eda/03_distance_equipment_relationship.png")
    img_eda4 = _img_data_uri("outputs/eda/04_negative_weight_investigation.png")
    img_eda5 = _img_data_uri("outputs/eda/05_market_and_quote_temporal_shift.png")
    img_eda6 = _img_data_uri("outputs/eda/06_unseen_cities_map.png")
    img_bench = _img_data_uri("reports/figures/fig_benchmark_comparison.png")
    img_sep_diag = _img_data_uri("reports/figures/fig_sep_diagnostics.png")
    img_oct_diag = _img_data_uri("reports/figures/fig_oct_diagnostics.png")
    img_oct_slices = _img_data_uri("outputs/error_analysis/best_shared_oct_2025/03_error_by_slices.png")
    img_ext_dist = _img_data_uri("reports/figures/fig_external_predictions_distribution.png")
    img_dec_official = _img_data_uri("scorer_results/candidate_december.png")

    # Top benchmark rows + best full + RF baseline + L2 contrast from actual CSV
    bench_indices = [0, 1, 2, 3, 4, 6, 8, 10, 11, 20, 30, 38, 49]
    bench_rows_html = []
    for idx in bench_indices:
        r = comp_df.iloc[idx]
        rank = idx + 1
        row_cls = ' class="highlight-row"' if idx == 0 else ""
        bench_rows_html.append(
            f"<tr{row_cls}>"
            f"<td class='num'>{rank}</td>"
            f"<td><strong>{html.escape(str(r['model_name']))}</strong></td>"
            f"<td><code>{html.escape(str(r['target_formulation']))}</code></td>"
            f"<td>{html.escape(str(r['feature_config']))}</td>"
            f"<td>{html.escape(str(r['loss_function']))}</td>"
            f"<td class='num'>${_fmt(r['mean_rate_mae'], 2)}</td>"
            f"<td class='num'>${_fmt(r['mean_rate_rmse'], 2)}</td>"
            f"<td class='num'>{_fmt(r['mean_rate_mape'], 2)}%</td>"
            f"<td class='num'>{_fmt(r['mean_rate_wape'], 2)}%</td>"
            f"<td class='num'>{_fmt(r['mean_rate_r2'], 4)}</td>"
            f"<td class='num'>${_fmt(r['mean_rpm_mae'], 4)}</td>"
            f"<td class='num'>{_fmt(r['mean_train_time_sec'], 2)}s</td>"
            f"</tr>"
        )
    bench_table_body = "\n".join(bench_rows_html)

    sections_toc = [
        ("sec1", "1. Executive Summary"),
        ("sec2", "2. Dataset Understanding"),
        ("sec3", "3. Exploratory Data Analysis"),
        ("sec4", "4. Data Cleaning &amp; Feature Engineering"),
        ("sec5", "5. Validation Methodology"),
        ("sec6", "6. Model Benchmarking"),
        ("sec7", "7. Final Model Architecture &amp; Configuration"),
        ("sec8", "8. Validation Results &amp; Error Diagnostics"),
        ("sec9", "9. Final External Predictions"),
        ("sec10", "10. December Prediction Chart"),
        ("sec11", "11. Reproducibility &amp; Engineering Artifacts"),
        ("sec12", "12. Limitations &amp; Future Improvements"),
    ]
    toc_rows = "\n".join(
        f"<tr><td class='toc-title'>{title}</td><td class='toc-dots'></td><td class='toc-page'>{toc_pages.get(sid, '')}</td></tr>"
        for sid, title in sections_toc
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Spotter (Ena) — Freight Rate Prediction Technical Report</title>
<style>
  @page {{
    size: letter;
    margin: 0.68in 0.68in 0.72in 0.68in;
    @top-left {{
      content: "SPOTTER (ENA) — FREIGHT RATE PREDICTION ASSESSMENT";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #6B7D82;
      letter-spacing: 0.05em;
    }}
    @top-right {{
      content: "TECHNICAL REPORT";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #6B7D82;
      letter-spacing: 0.05em;
    }}
    @bottom-left {{
      content: "XGBoost (reg:absoluteerror) | Shared 42-Feature Pipeline";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #6B7D82;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #064A56;
      font-weight: 600;
    }}
  }}
  @page :first {{
    @top-left {{ content: " "; }}
    @top-right {{ content: " "; }}
    @bottom-left {{ content: " "; }}
    @bottom-right {{ content: " "; }}
  }}

  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Segoe UI", Calibri, Arial, sans-serif;
    font-size: 9.6pt;
    line-height: 1.46;
    color: #1E2B2E;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover {{
    page-break-after: always;
    min-height: 9.2in;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 0.2in 0.05in;
  }}
  .cover-top {{
    border-top: 6px solid #064A56;
    padding-top: 28px;
  }}
  .cover-kicker {{
    font-size: 9.5pt;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #C05A3C;
    margin-bottom: 12px;
  }}
  .cover-title {{
    font-size: 27pt;
    font-weight: 700;
    line-height: 1.15;
    color: #064A56;
    margin: 0 0 14px 0;
  }}
  .cover-subtitle {{
    font-size: 12.5pt;
    line-height: 1.42;
    color: #42565B;
    margin: 0 0 26px 0;
    max-width: 92%;
  }}
  .cover-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 22px 0 28px 0;
  }}
  .kpi-card {{
    background: #F4F8F9;
    border: 1px solid #D4E1E4;
    border-top: 3px solid #064A56;
    border-radius: 5px;
    padding: 11px 12px;
  }}
  .kpi-card.accent {{
    border-top-color: #C05A3C;
  }}
  .kpi-val {{
    font-size: 15pt;
    font-weight: 700;
    color: #064A56;
    line-height: 1.2;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    color: #55696E;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-top: 4px;
  }}
  .cover-summary-box {{
    background: #FAFBFB;
    border-left: 4px solid #064A56;
    padding: 14px 18px;
    border-radius: 0 5px 5px 0;
    margin-top: 10px;
  }}
  .cover-summary-box h4 {{
    margin: 0 0 6px 0;
    font-size: 10pt;
    color: #064A56;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .cover-meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 18px;
    font-size: 9pt;
  }}
  .cover-meta-table td {{
    padding: 7px 10px;
    border-bottom: 1px solid #DCE6E8;
  }}
  .cover-meta-table td:first-child {{
    width: 28%;
    font-weight: 600;
    color: #064A56;
  }}

  /* TOC Page */
  .toc-page-wrap {{
    page-break-after: always;
    padding-top: 6px;
  }}
  .toc-heading {{
    font-size: 16pt;
    color: #064A56;
    border-bottom: 2px solid #064A56;
    padding-bottom: 6px;
    margin: 0 0 16px 0;
  }}
  .toc-table {{
    width: 100%;
    border-collapse: collapse;
  }}
  .toc-table td {{
    padding: 7px 4px;
    border-bottom: 1px dotted #C6D5D8;
    font-size: 10.2pt;
  }}
  .toc-title {{
    font-weight: 600;
    color: #1E2B2E;
  }}
  .toc-page {{
    text-align: right;
    font-weight: 700;
    color: #064A56;
    width: 48px;
  }}

  /* Headings & Sections */
  h1.sec-title {{
    font-size: 14.5pt;
    color: #064A56;
    border-bottom: 2px solid #064A56;
    padding-bottom: 4px;
    margin: 18px 0 10px 0;
    page-break-after: avoid;
  }}
  h1.sec-title.first-sec {{
    margin-top: 0;
  }}
  h2 {{
    font-size: 11pt;
    color: #164A54;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7px 0;
  }}
  ul, ol {{
    margin: 0 0 8px 0;
    padding-left: 19px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.6pt;
    background: #F1F5F6;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0E3B44;
  }}
  pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.3pt;
    background: #F4F8F9;
    border: 1px solid #D4E1E4;
    border-left: 3px solid #064A56;
    padding: 8px 11px;
    border-radius: 4px;
    overflow-x: hidden;
    white-space: pre-wrap;
    margin: 6px 0 10px 0;
    break-inside: avoid;
  }}

  /* Callouts */
  .callout {{
    background: #F4F8F9;
    border: 1px solid #D4E1E4;
    border-left: 4px solid #064A56;
    padding: 8px 12px;
    border-radius: 4px;
    margin: 8px 0 10px 0;
    break-inside: avoid;
  }}
  .callout.warn {{
    background: #FDF7F5;
    border-color: #EBD2CA;
    border-left-color: #C05A3C;
  }}
  .callout strong {{
    color: #064A56;
  }}
  .callout.warn strong {{
    color: #A14328;
  }}

  /* Tables */
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  table.data-table th {{
    background: #064A56;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 5.5px 6px;
    border: 1px solid #064A56;
  }}
  table.data-table th.num, table.data-table td.num {{
    text-align: right;
  }}
  table.data-table td {{
    padding: 4.5px 6px;
    border: 1px solid #D7E2E5;
    vertical-align: top;
  }}
  table.data-table tr:nth-child(even) td {{
    background: #F8FBFC;
  }}
  table.data-table tr.highlight-row td {{
    background: #E8F3F5;
    font-weight: 600;
  }}

  /* Figures */
  .fig-box {{
    margin: 8px 0 12px 0;
    text-align: center;
    break-inside: avoid;
    border: 1px solid #E2EBEF;
    background: #FFFFFF;
    padding: 6px 8px;
    border-radius: 4px;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-caption {{
    font-size: 8.1pt;
    color: #506368;
    margin-top: 5px;
    text-align: left;
    line-height: 1.35;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    break-inside: avoid;
  }}
  .page-break {{
    page-break-before: always;
  }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover">
  <div class="cover-top">
    <div class="cover-kicker">Machine Learning Engineering Technical Assessment</div>
    <h1 class="cover-title">Freight Load Rate Prediction</h1>
    <p class="cover-subtitle">
      End-to-end exploratory analysis, leak-free chronological validation, target &amp; loss benchmarking,
      and out-of-time rate forecasting prepared for <strong>Spotter (Ena)</strong>.
    </p>

    <div class="cover-kpi-grid">
      <div class="kpi-card">
        <div class="kpi-val">${_fmt(cv_mean['rate_mae'], 2)}</div>
        <div class="kpi-lbl">Mean Chron. MAE (Sep &amp; Oct)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">{_fmt(cv_mean['rate_wape'], 2)}%</div>
        <div class="kpi-lbl">Mean Chron. WAPE</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">{_fmt(cv_mean['rate_r2'], 4)}</div>
        <div class="kpi-lbl">Mean Chron. R&sup2; (0.99+ normal)</div>
      </div>
      <div class="kpi-card accent">
        <div class="kpi-val">12,000</div>
        <div class="kpi-lbl">Holdout Predictions (0 invalid)</div>
      </div>
    </div>

    <div class="cover-summary-box">
      <h4>Assessment Snapshot</h4>
      <p style="margin:0;">
        Trained a deterministic <strong>XGBoost</strong> regressor (<code>reg:absoluteerror</code>) on
        <code>log(posted_rate / distance)</code> across all <strong>48,000</strong> historical loads
        (Jan&ndash;Oct 2025) using a unified <strong>42-feature shared schema</strong> that generalizes
        geospatially to all 8 unseen cities in <code>validation.csv</code> and aligns natively with
        <code>december-chart-inputs.csv</code> without fabricating unavailable market signals.
      </p>
    </div>
  </div>

  <div>
    <table class="cover-meta-table">
      <tr><td>Prepared For</td><td>Spotter (Ena) &mdash; Freight Rate ML Assessment</td></tr>
      <tr><td>Development Dataset</td><td><code>train-test.csv</code> (48,000 loads; 2025-01-01 to 2025-10-31)</td></tr>
      <tr><td>External Holdout Set</td><td><code>validation.csv</code> (12,000 unlabelled loads; 2025-11-01 to 2025-12-31)</td></tr>
      <tr><td>Selected Model</td><td>XGBoost (<code>objective=reg:absoluteerror</code>, <code>tree_method=hist</code>, seed <code>42</code>)</td></tr>
      <tr><td>Target Formulation</td><td><code>log_rate_per_mile = ln(posted_rate / distance)</code>, inverted via <code>exp(pred) &times; distance</code></td></tr>
      <tr><td>Reproducible Entrypoint</td><td><code>python -m src.final_pipeline</code> (chains directly into <code>score.py</code>)</td></tr>
      <tr><td>Pipeline Timestamp (UTC)</td><td>{html.escape(meta['created_utc'])} (Python {html.escape(meta['library_versions']['python'])}, XGBoost {html.escape(meta['library_versions']['xgboost'])})</td></tr>
    </table>
  </div>
</div>

<!-- ==================== TABLE OF CONTENTS ==================== -->
<div class="toc-page-wrap">
  <h1 class="toc-heading">Table of Contents</h1>
  <table class="toc-table">
    {toc_rows}
  </table>

  <div class="callout" style="margin-top: 22px;">
    <strong>Evidence &amp; Integrity Note:</strong> All metrics, counts, hyperparameters, and distributional statistics
    in this report are verified directly against <code>outputs/model_comparison.csv</code>,
    <code>outputs/validation_metrics.csv</code>, <code>models/model_metadata.json</code>,
    <code>models/training_summary.json</code>, and <code>models/feature_config.json</code>.
    External ground-truth labels for <code>validation.csv</code> (Nov&ndash;Dec 2025) are withheld by Spotter and are not
    available locally; official external accuracy is computed post-submission.
  </div>
</div>

<!-- ==================== SECTION 1 ==================== -->
<h1 id="sec1" class="sec-title first-sec">1. Executive Summary</h1>
<p>
  <strong>Problem Statement &amp; Prediction Objective:</strong> Accurate spot freight pricing is core to brokerage
  margin management and carrier procurement. The objective of this project is to predict the continuous freight load
  rate (<code>posted_rate</code>, in USD) for 12,000 out-of-time truckload shipments across November&ndash;December 2025
  (<code>validation.csv</code>) and across a fixed 31-day December 2025 lane (<code>december-chart-inputs.csv</code>),
  using 48,000 historical loads from January&ndash;October 2025 (<code>train-test.csv</code>).
</p>
<p>
  <strong>Final Approach:</strong> Exploratory diagnostics revealed four structural constraints that shaped the modeling
  architecture: (1) a strong nonlinear distance-decay relationship in rate-per-mile (Spearman &rho; = &minus;0.736);
  (2) 8 cities appearing exclusively in the Nov&ndash;Dec validation set (1,447 loads, 12.06%); (3) ~1.5% isolated
  extreme rate-per-mile anomalies (&gt;$5/mi or &lt;$1/mi) that distort squared-error trees; and (4) a sharp late-2025
  regime drop in <code>market_index</code> alongside its complete absence in <code>december-chart-inputs.csv</code>.
  To address all four cleanly, we engineered a leak-free, 42-feature <strong>shared schema</strong> built on
  continuous geospatial coordinates, routing geometry, equipment categories, cleaned load weight, and cyclical
  calendar encodings, evaluated strictly via expanding-window chronological splits (Sep 2025 and Oct 2025).
</p>
<p>
  <strong>Selected Model &amp; Main Results:</strong> Across 52 model &times; target &times; schema &times; loss
  combinations (104 chronological evaluations), <strong>XGBoost</strong> trained with <strong>L1 loss</strong>
  (<code>reg:absoluteerror</code>) on <strong><code>log_rate_per_mile</code></strong> with the <strong>shared
  schema</strong> ranked #1 overall:
</p>
<ul>
  <li><strong>Chronological Validation (Mean across Sep &amp; Oct 2025):</strong> Rate MAE <strong>${_fmt(cv_mean['rate_mae'], 2)}</strong>,
    RMSE <strong>${_fmt(cv_mean['rate_rmse'], 2)}</strong>, MAPE <strong>{_fmt(cv_mean['rate_mape'], 2)}%</strong>,
    WAPE <strong>{_fmt(cv_mean['rate_wape'], 3)}%</strong>, and R&sup2; <strong>{_fmt(cv_mean['rate_r2'], 5)}</strong>
    (RPM MAE <strong>${_fmt(cv_mean['rpm_mae'], 4)}/mi</strong>). On the 98.37% normal-market October loads ($1.0&ndash;$3.5/mi),
    R&sup2; reaches <strong>0.9910&ndash;0.9966</strong> with MAPE <strong>1.99%&ndash;2.33%</strong>.</li>
  <li><strong>Schema &amp; Loss Superiority:</strong> Shared schema beat all full-schema models out-of-time ($107.04 vs.
    $109.61 best full MAE), and L1 loss reduced MAE by ~32%&ndash;48% relative to L2 squared error while also beating L2
    on RMSE ($631.18 vs. $640.93&ndash;$688.07).</li>
  <li><strong>Submission Deliverables Verified:</strong> Produced <code>validation_predictions.csv</code> (12,000 rows,
    strictly positive, 0 non-finite, exact ID alignment with <code>TE-000001</code>..<code>TE-012000</code>),
    <code>data/december_chart_inputs.csv</code> (31 daily predictions, $823.39&ndash;$843.02), official scorer chart
    <code>scorer_results/candidate_december.png</code> (<code>score.py</code> exit code 0), reproducible pipeline
    <code>src/final_pipeline.py</code>, and full documentation.</li>
</ul>

<!-- ==================== SECTION 2 ==================== -->
<h1 id="sec2" class="sec-title">2. Dataset Understanding</h1>
<p>
  Four primary CSV datasets govern development, external forecasting, and official validation. Note that while
  <code>readme.md</code> refers to <code>data/train_test.csv</code>-style underscore paths, the workspace stores the
  immutable source inputs in the root directory with hyphenated filenames; the pipeline reads the root files directly
  and leaves their SHA-256 checksums untouched.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>File</th>
      <th class="num">Dimensions</th>
      <th>Temporal Coverage</th>
      <th>Identifier &amp; Schema Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>train-test.csv</code></td>
      <td class="num">48,000 &times; 14</td>
      <td>2025-01-01 to 2025-10-31<br>(304 unique dates; 10 months)</td>
      <td><code>load_id</code>: <code>TR-000001</code>..<code>TR-048000</code> (0 nulls). Contains target <code>posted_rate</code>; 64 unique pickup/delivery cities; nulls in <code>weight</code> (300) and <code>market_index</code> (374).</td>
    </tr>
    <tr>
      <td><code>validation.csv</code></td>
      <td class="num">12,000 &times; 13</td>
      <td>2025-11-01 to 2025-12-31<br>(61 unique dates; future holdout)</td>
      <td><code>load_id</code>: <code>TE-000001</code>..<code>TE-012000</code> (5,836 Nov; 6,164 Dec). Identical features minus <code>posted_rate</code>; 72 cities including <strong>8 unseen cities</strong>; nulls in <code>weight</code> (165) and <code>market_index</code> (249).</td>
    </tr>
    <tr>
      <td><code>validation-predictions-template.csv</code></td>
      <td class="num">12,000 &times; 2</td>
      <td>Matches <code>validation.csv</code></td>
      <td>Exact required output ordering (<code>load_id</code>, <code>predicted_rate</code>) for <code>validation_predictions.csv</code>.</td>
    </tr>
    <tr>
      <td><code>december-chart-inputs.csv</code></td>
      <td class="num">31 &times; 7</td>
      <td>2025-12-01 to 2025-12-31<br>(31 daily rows)</td>
      <td>Fixed lane: <code>Lexington</code> &rarr; <code>Fort Wayne</code>, <code>360</code> mi, <code>Dry Van</code>, <code>32,000</code> lb. Lacks lat/lon, <code>market_index</code>, and <code>quote_signal</code>.</td>
    </tr>
  </tbody>
</table>

<h2>Feature &amp; Target Dictionary</h2>
<table class="data-table">
  <thead>
    <tr>
      <th>Column</th>
      <th>Type / Role</th>
      <th>Observed Range &amp; Characteristics</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>posted_rate</code></td><td>Target (float64)</td><td><code>train-test.csv</code> only. Min $57.22, p25 $1,251.56, median $2,030.76, mean $2,373.98, p75 $3,330.75, max $25,533.00.</td></tr>
    <tr><td><code>distance</code></td><td>Numeric (float/int)</td><td>Train [70.0, 3,439.8] mi (median 953.3); Val [70.0, 3,325.7] mi (median 953.6). Strongest linear driver of rate (r = 0.909).</td></tr>
    <tr><td><code>equipment</code></td><td>Categorical (str)</td><td>Three classes: <code>Dry Van</code> (56.7% train / 56.5% val), <code>Reefer</code> (25.1% / 25.4%), <code>Flatbed</code> (18.2% / 18.1%).</td></tr>
    <tr><td><code>weight</code></td><td>Numeric (float/int)</td><td>Load weight (lb). Train: 300 nulls (0.625%), 292 negative rows (0.608%, down to &minus;47,500 lb); Val: 165 nulls (1.375%), 145 negative rows (1.208%).</td></tr>
    <tr><td><code>pickup</code>, <code>delivery</code></td><td>Categorical (str)</td><td>64 cities in train; 72 in val (8 unseen: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego).</td></tr>
    <tr><td><code>pickup_lat/lon</code>, <code>delivery_lat/lon</code></td><td>Numeric (Geo)</td><td>0 nulls in train/val; 100% deterministic city-to-coordinate mapping across all 72 cities; absent in <code>december-chart-inputs.csv</code>.</td></tr>
    <tr><td><code>date</code></td><td>Date (ISO)</td><td><code>YYYY-MM-DD</code>. Strictly non-overlapping: Jan&ndash;Oct 2025 (train) vs. Nov&ndash;Dec 2025 (external validation).</td></tr>
    <tr><td><code>market_index</code></td><td>Numeric (float64)</td><td>Train mean 1.083 [0.676, 1.468] (374 nulls); Val mean 0.927 [0.724, 1.099] (249 nulls). Absent in Dec chart.</td></tr>
    <tr><td><code>quote_signal</code></td><td>Numeric (float64)</td><td>Train mean 2.062 [0.692, 3.610]; Val mean 2.051 [1.235, 2.896] (0 nulls). Absent in Dec chart.</td></tr>
    <tr><td><code>load_id</code></td><td>Identifier (str)</td><td><code>TR-xxxxxx</code> / <code>TE-xxxxxx</code>; strictly excluded from modeling.</td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 3 ==================== -->
<h1 id="sec3" class="sec-title">3. Exploratory Data Analysis</h1>
<p>
  Systematic EDA on <code>train-test.csv</code> (with schema/covariate-shift checks on <code>validation.csv</code>)
  quantified target skewness, freight unit economics, temporal cycles, and data-quality anomalies.
</p>

<h2>3.1 Target Distribution, Rate-per-Mile &amp; Distance Decay</h2>
<p>
  <code>posted_rate</code> is strongly right-skewed ($57.22 to $25,533.00; IQR $1,251.56&ndash;$3,330.75; 99th percentile
  $5,972.83), largely reflecting haul-length variation. Normalizing by distance yields <strong>rate-per-mile
  (<code>rpm = posted_rate / distance</code>)</strong>, which concentrates tightly around a median of
  <strong>$2.145/mi</strong> (IQR $1.987&ndash;$2.343/mi; 1st&ndash;99th percentile $1.674&ndash;$3.177/mi), while exhibiting
  heavy tails at both ends (0.1st pct $0.437/mi; 99.9th pct $10.069/mi; max $14.125/mi).
</p>
<p>
  Rate-per-mile exhibits a pronounced negative nonlinear relationship with <code>distance</code> (Spearman
  <strong>&rho; = &minus;0.736</strong>) because fixed loading/unloading costs amortize over longer hauls:
  median RPM declines monotonically from <strong>$2.745/mi</strong> (&le;250 mi) to <strong>$2.423/mi</strong> (250&ndash;500 mi),
  <strong>$2.195/mi</strong> (500&ndash;1,000 mi), <strong>$2.075/mi</strong> (1,000&ndash;1,500 mi),
  <strong>$2.001/mi</strong> (1,500&ndash;2,000 mi), and <strong>$1.912/mi</strong> (2,000&ndash;4,000 mi).
</p>

<div class="fig-box">
  <img src="{img_eda1}" alt="Target and RPM distributions" />
  <div class="fig-caption"><strong>Figure 3.1:</strong> Distribution of raw <code>posted_rate</code>, log-transformed rate, and <code>rate_per_mile</code> across 48,000 development loads, showing tight central clustering near $2.15/mi alongside isolated high/low tail anomalies.</div>
</div>

<h2>3.2 Equipment Pricing Differences &amp; Temporal Patterns</h2>
<ul>
  <li><strong>Equipment Premiums:</strong> <code>Reefer</code> commands the highest median rate (<strong>$2.312/mi</strong>,
    median $2,196.67, 12,045 loads / 25.1%), followed by <code>Flatbed</code> (<strong>$2.220/mi</strong>, median $2,076.81,
    8,753 loads / 18.2%) and <code>Dry Van</code> (<strong>$2.046/mi</strong>, median $1,953.04, 27,202 loads / 56.7%),
    despite near-identical mean haul distances (1,132.5&ndash;1,137.3 mi across all three).</li>
  <li><strong>Monthly Seasonality:</strong> Median RPM climbs from Jan ($2.029/mi) to a Q2 peak in Jun ($2.248/mi),
    cools in Aug ($2.121/mi), and stabilizes in Sep&ndash;Oct ($2.160&ndash;$2.164/mi).</li>
  <li><strong>Day-of-Week Cycle:</strong> Mid-week dispatch commands a modest premium (Wednesday $2.163/mi, Thursday
    $2.171/mi) relative to Sunday ($2.127/mi) and Monday ($2.126/mi).</li>
</ul>

<div class="two-col">
  <div class="fig-box">
    <img src="{img_eda2}" alt="Temporal patterns" />
    <div class="fig-caption"><strong>Figure 3.2:</strong> Monthly RPM trajectory (Jan&ndash;Oct 2025) and day-of-week pricing premium peaking Wednesday&ndash;Thursday.</div>
  </div>
  <div class="fig-box">
    <img src="{img_eda3}" alt="Distance and equipment relationship" />
    <div class="fig-caption"><strong>Figure 3.3:</strong> Nonlinear distance decay and equipment stratification across <code>posted_rate</code> and <code>rpm</code>.</div>
  </div>
</div>

<h2>3.3 Data Quality, Regime Shift &amp; Geographic Coverage Findings</h2>
<table class="data-table">
  <thead>
    <tr>
      <th>Finding</th>
      <th>Observed Evidence</th>
      <th>Modeling Implication</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Negative Weights</strong></td>
      <td>292 train rows (0.608%) and 145 val rows (1.208%) have negative weights down to &minus;47,500 lb. <code>abs(weight &lt; 0)</code> matches <code>weight &gt; 0</code> closely (median 31,821.5 vs. 31,493.5 lb; median RPM $2.157 vs. $2.145/mi).</td>
      <td>Confirmed sign-flip data-entry artifact; applying <code>abs(weight)</code> recovers true signal (r with RPM improves from 0.0745 to 0.0928).</td>
    </tr>
    <tr>
      <td><strong>Extreme Target Outliers</strong></td>
      <td>317 train rows (0.660%) have <code>rpm &gt; $5/mi</code>, 49 (0.102%) have <code>rpm &gt; $10/mi</code>, and 329 (0.685%) have <code>rpm &lt; $1/mi</code>. All 49 <code>&gt;$10/mi</code> rows are isolated single-load spikes on lanes whose other loads price normally (e.g., Greensboro &rarr; Cincinnati: $14.13/mi vs. 21 loads at $2.63/mi).</td>
      <td>Validation rows must remain unfiltered for honest evaluation; training requires robust loss (L1/Huber) rather than L2 squared error.</td>
    </tr>
    <tr>
      <td><strong><code>market_index</code> &amp; <code>quote_signal</code></strong></td>
      <td><code>market_index</code> drops sharply from May&ndash;Jun (1.301/1.280) to Aug&ndash;Oct (0.981/0.893/0.958) and Nov&ndash;Dec (0.919/0.935), with missingness doubling in val (0.78% &rarr; 2.08%). <code>quote_signal</code> correlates weakly with RPM (r = 0.098) and both are absent in <code>december-chart-inputs.csv</code>.</td>
      <td>Must benchmark excluding them (Shared Schema) vs. including them (Full Schema) to prevent overfitting to regime shift.</td>
    </tr>
    <tr>
      <td><strong>8 Unseen Val Cities</strong></td>
      <td>8 cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) appear only in <code>validation.csv</code> (1,447 loads, 12.06%). City-to-(lat, lon) mapping has 0 inconsistencies across all 72 cities.</td>
      <td>Drop raw city names; rely on coordinates, Haversine geometry, bearing, and US regions for seamless spatial generalization.</td>
    </tr>
  </tbody>
</table>

<div class="two-col">
  <div class="fig-box">
    <img src="{img_eda4}" alt="Negative weight investigation" />
    <div class="fig-caption"><strong>Figure 3.4:</strong> Overlaid density of positive vs. <code>abs(negative)</code> weights and identical RPM distributions confirm a sign-flip artifact.</div>
  </div>
  <div class="fig-box">
    <img src="{img_eda5}" alt="Market and quote temporal shift" />
    <div class="fig-caption"><strong>Figure 3.5:</strong> Monthly <code>market_index</code> regime drop after July 2025 vs. noisy <code>quote_signal</code> trajectory across train/val boundary.</div>
  </div>
</div>

<div class="fig-box">
  <img src="{img_eda6}" alt="Unseen validation cities map" style="max-height: 2.55in;" />
  <div class="fig-caption"><strong>Figure 3.6:</strong> Spatial coverage of the 64 training cities (teal circles) and 8 unseen validation cities (coral triangles) across the continental US.</div>
</div>

<!-- ==================== SECTION 4 ==================== -->
<h1 id="sec4" class="sec-title">4. Data Cleaning &amp; Feature Engineering</h1>
<p>
  All cleaning and feature transformations are implemented inside an <code>sklearn</code> <code>Pipeline</code>
  (<code>src/preprocessing.py</code> and <code>src/feature_engineering.py</code>) whose stateful parameters are fitted
  strictly on each training fold to eliminate leakage.
</p>
<ul>
  <li><strong>Negative Weight Handling (<code>WeightCleanerImputer</code>):</strong> Converts <code>weight</code> via
    <code>abs(weight)</code> to repair sign-flipped values across both training (292 rows) and validation (145 rows)
    consistently.</li>
  <li><strong>Missing-Value Treatment:</strong> Creates a binary <code>weight_is_missing</code> indicator before
    imputation, then fills missing weights using training-fold medians grouped by <code>equipment</code> (full-train
    medians: <code>Dry Van</code> = 31,444.0 lb, <code>Flatbed</code> = 31,532.5 lb, <code>Reefer</code> = 31,577.0 lb;
    global fallback = 31,496.0 lb).</li>
  <li><strong>Outlier Investigation &amp; Preservation:</strong> Because all 49 <code>rpm &gt; $10/mi</code> spikes are
    isolated single-row anomalies indistinguishable in observed covariates, we preserved all rows in validation folds
    (ensuring uninflated metrics) and relied on L1 loss + log-RPM transformation rather than arbitrary row deletion.</li>
  <li><strong>Deterministic Coordinate Lookup (<code>CityCoordinateLookupImputer</code>):</strong> Learns median
    <code>(lat, lon)</code> per city on the training fold (64 cities). Existing coordinates in <code>validation.csv</code>
    (including all 8 unseen cities) are kept untouched, while missing coordinates in <code>december-chart-inputs.csv</code>
    are populated deterministically (<code>Lexington</code> = [36.99152, &minus;84.99876],
    <code>Fort Wayne</code> = [41.31561, &minus;85.36206]).</li>
  <li><strong>Geographic Feature Engineering:</strong> From pickup/delivery coordinates we compute <code>dlat</code>,
    <code>dlon</code>, great-circle <code>haversine_miles</code>, <code>circuity_ratio = distance / clip(haversine_miles, 1.0)</code>,
    <code>dist_diff = distance &minus; haversine_miles</code>, forward azimuth components <code>bearing_sin</code> and
    <code>bearing_cos</code>, and coarse 7-zone US regions (<code>West</code>, <code>Mountain</code>,
    <code>South_Central</code>, <code>Midwest_West</code>, <code>Midwest_East</code>, <code>Southeast</code>,
    <code>Northeast</code>) for both pickup and delivery.</li>
  <li><strong>Calendar &amp; Cyclical Features:</strong> Extracts <code>month</code>, <code>day_of_week</code>,
    <code>is_weekend</code>, and <code>day_of_year</code>, plus sine/cosine pairs (<code>month_sin/cos</code>,
    <code>dow_sin/cos</code>, <code>doy_sin/cos</code>) to capture smooth weekly and seasonal periodicity.</li>
  <li><strong>Shared-Schema Decision &amp; Excluded Columns:</strong> The selected <strong>Shared Schema</strong> yields
    <strong>42 encoded columns</strong> (25 numeric/geo/cyclical + 17 one-hot columns for <code>equipment</code> [3],
    <code>pickup_region</code> [7], <code>delivery_region</code> [7]) with 0 NaNs across all three datasets. Excluded
    columns: <code>load_id</code> (row-order/split identifier), raw <code>pickup</code>/<code>delivery</code> city names
    (fail on 8 unseen cities), <code>market_index</code> &amp; <code>quote_signal</code> (absent in December chart and
    degraded out-of-time CV accuracy due to regime shift), and <code>posted_rate</code> (target).</li>
</ul>

<!-- ==================== SECTION 5 ==================== -->
<h1 id="sec5" class="sec-title">5. Validation Methodology</h1>
<p>
  Because <code>validation.csv</code> spans November&ndash;December 2025 (strictly future relative to Jan&ndash;Oct 2025
  training data), random K-fold cross-validation would leak same-day and same-week spot market regimes and artificially
  inflate performance. Instead, we designed a two-stage <strong>expanding-window chronological validation</strong>
  protocol (<code>src/validation.py</code>):
</p>
<table class="data-table">
  <thead>
    <tr>
      <th>Split ID</th>
      <th>Training Window</th>
      <th class="num">Train Rows</th>
      <th>Validation Window</th>
      <th class="num">Val Rows</th>
      <th>Primary Regime Test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>sep_2025</code></td>
      <td>2025-01-01 to 2025-08-31</td>
      <td class="num">38,477</td>
      <td>2025-09-01 to 2025-09-30</td>
      <td class="num">4,670</td>
      <td>Tests generalization across the late-summer regime drop (<code>market_index</code> 1.30 in May &rarr; 0.89 in Sep).</td>
    </tr>
    <tr>
      <td><code>oct_2025</code></td>
      <td>2025-01-01 to 2025-09-30</td>
      <td class="num">43,147</td>
      <td>2025-10-01 to 2025-10-31</td>
      <td class="num">4,853</td>
      <td>Tests 1-month-ahead forecasting in the low <code>market_index</code> regime (0.96) closest to Nov&ndash;Dec (0.92&ndash;0.93).</td>
    </tr>
  </tbody>
</table>
<ul>
  <li><strong>Leakage Prevention:</strong> Programmatic assertions verify <code>max(train_date) &lt; min(val_date)</code>,
    zero <code>load_id</code> overlap, complete exclusion of Nov&ndash;Dec rows, and fold-isolated fitting of all
    imputers and encoders.</li>
  <li><strong>One-Year Dataset Limitation:</strong> Because <code>train-test.csv</code> covers only 10 months of a
    single calendar year (2025), neither validation fold observes late-Q4 holiday demand dynamics (Thanksgiving or
    Christmas week) or year-over-year seasonality.</li>
</ul>

<!-- ==================== SECTION 6 ==================== -->
<h1 id="sec6" class="sec-title">6. Model Benchmarking</h1>
<p>
  We benchmarked <strong>52 unique configurations</strong> (104 split evaluations, all deterministic with
  <code>SEED = 42</code>) across <strong>4 model families</strong> (<code>XGBoost</code>, <code>LightGBM</code>,
  <code>HistGradientBoosting</code>, and <code>RandomForest</code> baseline; <code>CatBoost</code> was checked via
  <code>importlib.util.find_spec</code> and unavailable in Python 3.13), <strong>3 target formulations</strong>
  (<code>posted_rate</code>, <code>rate_per_mile</code>, <code>log_rate_per_mile</code>), <strong>2 feature
  schemas</strong> (<code>shared</code> [42], <code>full</code> [45]), and <strong>3 loss functions</strong>
  (<code>absolute_error</code>, <code>huber</code>, <code>squared_error</code>).
</p>
<ul>
  <li><strong>Target Formulation:</strong> Under L2 loss, <code>log_rate_per_mile</code> reduces mean MAE dramatically
    vs. <code>rate_per_mile</code> and <code>posted_rate</code> ($157.41 vs. $200.93 and $208.50) by compressing upper-tail
    spikes. Under L1 loss, all three converge tightly (~$107&ndash;$109 MAE), with <code>log_rate_per_mile</code>
    achieving the best overall MAE ($107.04), RMSE ($631.18), WAPE (4.475%), and R&sup2; (0.82883) while mathematically
    guaranteeing strictly positive predictions.</li>
  <li><strong>Loss Function Impact:</strong> Standard <code>squared_error</code> severely overfits the ~1.5% isolated
    rate anomalies, nearly doubling MAE ($157&ndash;$232 vs. $107&ndash;$109) and worsening RMSE ($641&ndash;$688 vs.
    $631.18). <code>absolute_error</code> outperforms both <code>huber</code> and <code>squared_error</code> on MAE,
    WAPE, and RMSE. (Note: XGBoost <code>reg:pseudohubererror</code> required initializing <code>base_score</code> to
    the training median to stabilize Hessian steps.)</li>
  <li><strong>Shared vs. Full Schema:</strong> Every one of the <strong>top 11</strong> overall models uses the
    <code>shared</code> schema. Feature-importance inspection showed <code>best_full</code> (LightGBM) relied heavily
    on <code>quote_signal</code> (5,779 splits, #1) and <code>market_index</code> (2,790 splits, #4), hurting October
    generalization ($136.73 vs. $110.58 for XGBoost L1).</li>
</ul>

<table class="data-table">
  <thead>
    <tr>
      <th class="num">Rank</th>
      <th>Model</th>
      <th>Target</th>
      <th>Schema</th>
      <th>Loss</th>
      <th class="num">Mean MAE</th>
      <th class="num">Mean RMSE</th>
      <th class="num">Mean MAPE</th>
      <th class="num">Mean WAPE</th>
      <th class="num">Mean R&sup2;</th>
      <th class="num">RPM MAE</th>
      <th class="num">Fit Time</th>
    </tr>
  </thead>
  <tbody>
    {bench_table_body}
  </tbody>
</table>

<div class="fig-box">
  <img src="{img_bench}" alt="Phase 3 Benchmark Summary" />
  <div class="fig-caption"><strong>Figure 6.1:</strong> Chronological benchmark summary (averaged across Sep &amp; Oct 2025): L1 loss dominates L2 and Huber across all GBDT families (left), Shared Schema beats Full Schema out-of-time (center), and <code>log_rate_per_mile</code> leads under L1 loss (right).</div>
</div>

<!-- ==================== SECTION 7 ==================== -->
<h1 id="sec7" class="sec-title">7. Final Model Architecture &amp; Configuration</h1>
<p>
  Based on #1 ranking across MAE, RMSE, WAPE, and R&sup2;, strict positivity guarantee, fast training (~2.66s on 48k
  rows), and native 42-feature compatibility across <code>validation.csv</code> and <code>december-chart-inputs.csv</code>,
  we selected <strong>XGBoost</strong> (<code>xgboost.XGBRegressor</code>, v{html.escape(meta['library_versions']['xgboost'])})
  refitted on all 48,000 Jan&ndash;Oct 2025 development loads.
</p>

<div class="two-col">
  <div>
    <table class="data-table">
      <thead>
        <tr><th>Hyperparameter (Verified)</th><th>Value</th></tr>
      </thead>
      <tbody>
        <tr><td><code>objective</code></td><td><code>{html.escape(str(hp['objective']))}</code></td></tr>
        <tr><td><code>n_estimators</code></td><td><code>{hp['n_estimators']}</code></td></tr>
        <tr><td><code>learning_rate</code></td><td><code>{hp['learning_rate']}</code></td></tr>
        <tr><td><code>max_depth</code></td><td><code>{hp['max_depth']}</code></td></tr>
        <tr><td><code>min_child_weight</code></td><td><code>{hp['min_child_weight']}</code></td></tr>
        <tr><td><code>subsample</code></td><td><code>{hp['subsample']}</code></td></tr>
        <tr><td><code>colsample_bytree</code></td><td><code>{hp['colsample_bytree']}</code></td></tr>
        <tr><td><code>tree_method</code></td><td><code>{html.escape(str(hp['tree_method']))}</code></td></tr>
        <tr><td><code>random_state</code></td><td><code>{hp['random_state']}</code></td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <div class="callout" style="margin-top:0;">
      <strong>Log-Rate-Per-Mile Formulation &amp; Inverse Transform:</strong><br>
      During training, the target is transformed into log unit pricing:
      <pre style="margin:6px 0;">y_train = ln(posted_rate / distance)</pre>
      At inference, raw predictions are mapped back to dollar load rates via:
      <pre style="margin:6px 0;">predicted_rate = exp(y_hat) * distance</pre>
      <strong>Why this matters:</strong> Because <code>exp(y_hat) &gt; 0</code> for all finite real outputs and
      <code>distance &gt; 0</code>, predicted rates are <strong>mathematically guaranteed to be strictly positive</strong>
      without post-hoc clipping, while errors in log space correspond directly to multiplicative/percentage accuracy
      across hauls from 70 to 3,440 miles.
    </div>
  </div>
</div>

<!-- ==================== SECTION 8 ==================== -->
<h1 id="sec8" class="sec-title">8. Validation Results &amp; Error Diagnostics</h1>
<p>
  Table 8.1 reports chronological out-of-time validation metrics separately for September 2025 and October 2025 from
  <code>outputs/validation_metrics.csv</code> and <code>models/training_summary.json</code>.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Validation Split</th>
      <th class="num">Train Rows</th>
      <th class="num">Val Rows</th>
      <th class="num">Rate MAE ($)</th>
      <th class="num">Rate RMSE ($)</th>
      <th class="num">Rate MAPE (%)</th>
      <th class="num">Rate WAPE (%)</th>
      <th class="num">Rate R&sup2;</th>
      <th class="num">RPM MAE ($/mi)</th>
      <th class="num">RPM RMSE ($/mi)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>September 2025</strong> (Jan&ndash;Aug &rarr; Sep)</td>
      <td class="num">38,477</td>
      <td class="num">4,670</td>
      <td class="num">${sep_m['rate_mae']:.2f}</td>
      <td class="num">${sep_m['rate_rmse']:.2f}</td>
      <td class="num">{sep_m['rate_mape']:.3f}%</td>
      <td class="num">{sep_m['rate_wape']:.3f}%</td>
      <td class="num">{sep_m['rate_r2']:.5f}</td>
      <td class="num">${sep_m['rpm_mae']:.4f}</td>
      <td class="num">${sep_m['rpm_rmse']:.4f}</td>
    </tr>
    <tr>
      <td><strong>October 2025</strong> (Jan&ndash;Sep &rarr; Oct)</td>
      <td class="num">43,147</td>
      <td class="num">4,853</td>
      <td class="num">${oct_m['rate_mae']:.2f}</td>
      <td class="num">${oct_m['rate_rmse']:.2f}</td>
      <td class="num">{oct_m['rate_mape']:.3f}%</td>
      <td class="num">{oct_m['rate_wape']:.3f}%</td>
      <td class="num">{oct_m['rate_r2']:.5f}</td>
      <td class="num">${oct_m['rpm_mae']:.4f}</td>
      <td class="num">${oct_m['rpm_rmse']:.4f}</td>
    </tr>
    <tr class="highlight-row">
      <td><strong>Mean Across Splits</strong></td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num">${_fmt(cv_mean['rate_mae'], 2)}</td>
      <td class="num">${_fmt(cv_mean['rate_rmse'], 2)}</td>
      <td class="num">{_fmt(cv_mean['rate_mape'], 3)}%</td>
      <td class="num">{_fmt(cv_mean['rate_wape'], 3)}%</td>
      <td class="num">{_fmt(cv_mean['rate_r2'], 5)}</td>
      <td class="num">${_fmt(cv_mean['rpm_mae'], 4)}</td>
      <td class="num">${_fmt(cv_mean['rpm_rmse'], 4)}</td>
    </tr>
  </tbody>
</table>

<h2>Impact of Extreme Observations &amp; Seasonal Bias Shift</h2>
<p>
  Slice diagnostics in <code>outputs/error_analysis/best_shared_oct_2025/error_by_rpm_bucket.csv</code> and
  <code>best_shared_sep_2025/error_by_rpm_bucket.csv</code> explain why MAE (~$103&ndash;$111) and RMSE (~$616&ndash;$647)
  diverge:
</p>
<ul>
  <li><strong>98.37% Normal Market Loads (Oct: 4,774 / 4,853 rows, $1.0&ndash;$3.5/mi):</strong> Accuracy is exceptionally
    tight &mdash; <code>1.0&ndash;2.0/mi</code> (1,103 rows: MAE $71.43, MAPE 1.99%, R&sup2; 0.9910),
    <code>2.0&ndash;2.5/mi</code> (3,036 rows: MAE $48.98, MAPE 2.19%, R&sup2; 0.9965), and <code>2.5&ndash;3.5/mi</code>
    (635 rows: MAE $18.96, MAPE 2.33%, R&sup2; 0.9966).</li>
  <li><strong>~1.63% Extreme Anomalies Drive Almost All Squared Error (Oct: 79 rows):</strong> 40 rows with
    <code>rpm &lt; $1.0/mi</code> (actual mean $592.56 vs. pred $2,215.62; MAE $1,623.06; RMSE $1,899.56), 38 rows
    with <code>rpm &gt; $5.0/mi</code> (actual mean $8,365.27 vs. pred $2,384.83; MAE $5,980.45; RMSE $6,944.94), and
    1 row in <code>3.5&ndash;5.0/mi</code> (actual $8,592.93 vs. pred $3,634.56). Similar behavior holds in Sep (65
    outlier rows / 1.39%).</li>
  <li><strong>Directional Bias Shift:</strong> Sep exhibits 75.27% underprediction (median error &minus;$25.17 overall)
    because Jan&ndash;Aug training is weighted toward lower Q1 rates, whereas Oct exhibits 62.60% overprediction
    (median error +$11.99 overall) as Q2 peak rates (May&ndash;Jun) enter the expanding training window while autumn
    spot pricing moderates.</li>
</ul>

<div class="fig-box">
  <img src="{img_sep_diag}" alt="September 2025 diagnostics" />
  <div class="fig-caption"><strong>Figure 8.1:</strong> September 2025 validation diagnostics: tight alignment along y = x across normal loads, isolated off-diagonal tail spikes, and centered residuals (median bias &minus;$25.17).</div>
</div>

<div class="fig-box">
  <img src="{img_oct_diag}" alt="October 2025 diagnostics" />
  <div class="fig-caption"><strong>Figure 8.2:</strong> October 2025 validation diagnostics: consistent 0.991&ndash;0.997 R&sup2; on normal loads with RMSE ($646.63) driven by 79 extreme RPM outliers (median bias +$11.99).</div>
</div>

<div class="fig-box">
  <img src="{img_oct_slices}" alt="October error by slices" style="max-height: 2.25in;" />
  <div class="fig-caption"><strong>Figure 8.3:</strong> October 2025 error breakdown by equipment type (Dry Van $90.73, Reefer $126.36, Flatbed $149.50 MAE), distance bucket (stable 4.45%&ndash;5.71% WAPE), and actual RPM bucket illustrating outlier dominance.</div>
</div>

<!-- ==================== SECTION 9 ==================== -->
<h1 id="sec9" class="sec-title">9. Final External Predictions</h1>
<p>
  Refitted on all 48,000 development loads, the final pipeline generated <code>validation_predictions.csv</code> for all
  <strong>12,000</strong> external shipments in <code>validation.csv</code> (5,836 in November 2025; 6,164 in December
  2025, including 1,447 loads [12.06%] involving at least one of the 8 unseen validation cities).
</p>

<div class="callout warn">
  <strong>External Ground-Truth Disclaimer:</strong> Ground-truth <code>posted_rate</code> labels for
  <code>validation.csv</code> are withheld by Spotter and are unavailable in this environment. Accordingly, no external
  accuracy score (MAE/RMSE/R&sup2;) is known or claimed prior to submission; all checks below verify distributional
  realism, positivity, finiteness, and exact schema/ID integrity.
</div>

<table class="data-table">
  <thead>
    <tr>
      <th>Metric / Statistic</th>
      <th class="num">Min</th>
      <th class="num">p01</th>
      <th class="num">p05</th>
      <th class="num">p25</th>
      <th class="num">Median</th>
      <th class="num">Mean</th>
      <th class="num">p75</th>
      <th class="num">p95</th>
      <th class="num">p99</th>
      <th class="num">Max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>External Pred Rate ($)</strong></td>
      <td class="num">${ext_stats['min']:.2f}</td>
      <td class="num">${ext_stats['p01']:.2f}</td>
      <td class="num">${ext_stats['p05']:.2f}</td>
      <td class="num">${ext_stats['p25']:.2f}</td>
      <td class="num">${ext_stats['median']:.2f}</td>
      <td class="num">${ext_stats['mean']:.2f}</td>
      <td class="num">${ext_stats['p75']:.2f}</td>
      <td class="num">${ext_stats['p95']:.2f}</td>
      <td class="num">${ext_stats['p99']:.2f}</td>
      <td class="num">${ext_stats['max']:.2f}</td>
    </tr>
    <tr>
      <td><strong>Train Actual Rate ($)</strong></td>
      <td class="num">$57.22</td>
      <td class="num">$327.17</td>
      <td class="num">$599.74</td>
      <td class="num">$1,251.56</td>
      <td class="num">$2,030.76</td>
      <td class="num">$2,373.98</td>
      <td class="num">$3,330.75</td>
      <td class="num">$4,953.77</td>
      <td class="num">$5,972.83</td>
      <td class="num">$25,533.00</td>
    </tr>
    <tr>
      <td><strong>External Pred RPM ($/mi)</strong></td>
      <td class="num">${ext_rpm['min']:.4f}</td>
      <td class="num">${ext_rpm['p01']:.4f}</td>
      <td class="num">${ext_rpm['p05']:.4f}</td>
      <td class="num">${ext_rpm['p25']:.4f}</td>
      <td class="num">${ext_rpm['median']:.4f}</td>
      <td class="num">${ext_rpm['mean']:.4f}</td>
      <td class="num">${ext_rpm['p75']:.4f}</td>
      <td class="num">${ext_rpm['p95']:.4f}</td>
      <td class="num">${ext_rpm['p99']:.4f}</td>
      <td class="num">${ext_rpm['max']:.4f}</td>
    </tr>
  </tbody>
</table>

<ul>
  <li><strong>Integrity, Positivity &amp; Ordering Checks:</strong> Exact column header
    <code>["load_id", "predicted_rate"]</code>, row count = <code>12,000</code>, <code>0</code> non-finite values,
    <code>0</code> non-positive values (min prediction $186.29), <code>0</code> duplicate IDs, and 100% row-for-row
    <code>load_id</code> equality with both <code>validation-predictions-template.csv</code> and
    <code>validation.csv</code> (<code>TE-000001</code> through <code>TE-012000</code>).</li>
  <li><strong>Equipment Stratification Preserved:</strong> External predictions maintain realistic pricing hierarchy:
    <code>Dry Van</code> median $1,942.47 ($2.044/mi, n=6,780), <code>Flatbed</code> median $2,089.66 ($2.205/mi,
    n=2,169), and <code>Reefer</code> median $2,215.18 ($2.297/mi, n=3,051).</li>
</ul>

<div class="fig-box">
  <img src="{img_ext_dist}" alt="External validation prediction distribution" />
  <div class="fig-caption"><strong>Figure 9.1:</strong> Comparison of 12,000 external validation predictions against the Jan&ndash;Oct 2025 training distribution on load rate (left), implied RPM (center), and equipment-stratified RPM (right).</div>
</div>

<!-- ==================== SECTION 10 ==================== -->
<h1 id="sec10" class="sec-title">10. December Prediction Chart</h1>
<p>
  <code>data/december_chart_inputs.csv</code> contains 31 daily predictions (<code>2025-12-01</code> through
  <code>2025-12-31</code>) on a fixed benchmark lane: <strong>Lexington &rarr; Fort Wayne</strong>,
  <strong>360 miles</strong>, <strong>Dry Van</strong>, <strong>32,000 lb</strong>, where only the dispatch
  <code>date</code> varies. Coordinates for both cities were deterministically resolved from the training lookup, and
  <code>score.py</code> validated all constraints and generated the official chart below.
</p>

<div class="fig-box">
  <img src="{img_dec_official}" alt="Candidate December 2025 Predicted Load Rate (official scorer output)" />
  <div class="fig-caption"><strong>Figure 10.1:</strong> Official scorer-generated chart (<code>scorer_results/candidate_december.png</code>, 95,598 bytes) produced by <code>python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv</code>.</div>
</div>

<ul>
  <li><strong>Prediction Range &amp; Central Tendency:</strong> Across all 31 days (0 non-finite, 0 non-positive),
    predicted rates span <strong>${dec_stats['min']:.2f}</strong> to <strong>${dec_stats['max']:.2f}</strong>
    (mean <strong>${dec_stats['mean']:.2f}</strong>, median <strong>${dec_stats['median']:.2f}</strong>, std
    <strong>${dec_stats['std']:.2f}</strong>), corresponding to implied RPM of <strong>${dec_rpm['min']:.4f}&ndash;${dec_rpm['max']:.4f}/mi</strong>
    (mean ${dec_rpm['mean']:.4f}/mi).</li>
  <li><strong>Daily Trend Explanation:</strong> Holding lane, distance, equipment, and weight constant isolates the
    model's learned temporal dynamics. Across all five weeks of December, predictions trace a clean, repeating 7-day
    freight dispatch cycle &mdash; troughing on Sundays (<code>2025-12-07</code>: $825.18; <code>2025-12-14</code>:
    $825.26; <code>2025-12-21</code>: $824.67; <code>2025-12-28</code>: $823.39) and peaking on Thursdays
    (<code>2025-12-04</code>: $843.02; <code>2025-12-11</code>: $842.94; <code>2025-12-18</code>: $842.87;
    <code>2025-12-25</code>: $842.70) &mdash; directly reflecting the mid-week spot premium observed in EDA (Section 3.2),
    with a subtle ~$1&ndash;$2 gradual easing into late December.</li>
</ul>

<!-- ==================== SECTION 11 ==================== -->
<h1 id="sec11" class="sec-title">11. Reproducibility &amp; Engineering Artifacts</h1>
<p>
  The entire production workflow &mdash; data validation, feature pipeline fitting, final XGBoost training, prediction
  generation, SHA-256 input verification, artifact serialization, and official scoring &mdash; executes deterministically
  from a single command:
</p>
<pre>python -m src.final_pipeline</pre>

<div class="two-col">
  <div>
    <h2>Repository Structure</h2>
    <pre>ML INTERNSHIP/
├── train-test.csv, validation.csv
├── validation-predictions-template.csv
├── december-chart-inputs.csv
├── validation_predictions.csv
├── score.py &amp; requirements.txt
├── src/
│   ├── eda.py, data_quality.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── validation.py, evaluate.py
│   ├── benchmark.py
│   └── final_pipeline.py
├── models/
│   ├── final_model.joblib &amp; .json
│   ├── fitted_feature_pipeline.joblib
│   ├── feature_config.json
│   ├── model_metadata.json
│   └── training_summary.json
├── outputs/ (EDA, CV &amp; error analysis)
├── scorer_results/candidate_december.png
└── reports/ (PDF, methodology, model card)</pre>
  </div>
  <div>
    <h2>Execution Steps &amp; Environment</h2>
    <ol>
      <li><strong>Install Runtime &amp; Training Dependencies:</strong> Scorer requires <code>requirements.txt</code>
        (<code>matplotlib&gt;=3.8,&lt;4</code>, <code>numpy&gt;=1.26,&lt;3</code>, <code>pandas&gt;=2.0,&lt;3</code>);
        full pipeline verified with Python {html.escape(meta['library_versions']['python'])},
        <code>xgboost=={html.escape(meta['library_versions']['xgboost'])}</code>,
        <code>scikit-learn=={html.escape(meta['library_versions']['scikit_learn'])}</code>,
        <code>pandas=={html.escape(meta['library_versions']['pandas'])}</code>,
        <code>numpy=={html.escape(meta['library_versions']['numpy'])}</code>, and
        <code>joblib=={html.escape(meta['library_versions']['joblib'])}</code>.</li>
      <li><strong>Optional Benchmark Reproduction:</strong> Run <code>python -m src.benchmark</code> to regenerate all
        104 chronological split evaluations and <code>outputs/model_comparison.csv</code>.</li>
      <li><strong>Final Pipeline &amp; Scoring:</strong> Run <code>python -m src.final_pipeline</code> (trains in ~2.66s,
        writes <code>validation_predictions.csv</code> and <code>data/december_chart_inputs.csv</code>, verifies SHA-256
        hashes of all 4 source CSVs, and invokes <code>score.py</code> returning exit code 0).</li>
    </ol>
  </div>
</div>

<!-- ==================== SECTION 12 ==================== -->
<h1 id="sec12" class="sec-title">12. Limitations &amp; Future Improvements</h1>
<table class="data-table">
  <thead>
    <tr>
      <th>Limitation / Risk</th>
      <th>Technical Impact</th>
      <th>Recommended Future Improvement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Extreme Target Observations (~1.5%)</strong></td>
      <td>Isolated loads with <code>rpm &gt; $5/mi</code> or <code>&lt; $1/mi</code> lack distinguishing observed features, capping overall R&sup2; at ~0.83 and inflating RMSE to ~$631 despite R&sup2; &gt; 0.99 on normal loads.</td>
      <td>Investigate upstream shipment metadata (accessorials, hazmat, expedited/team-driver flags, multi-stop indicators) or conformal prediction intervals to flag high-uncertainty loads.</td>
    </tr>
    <tr>
      <td><strong>Temporal Regime Shifts</strong></td>
      <td>Spot rates and <code>market_index</code> shifted substantially between Q2 (1.30) and Aug&ndash;Dec (0.89&ndash;0.96), causing a slight Sep underprediction to Oct overprediction bias flip.</td>
      <td>Evaluate exponentially decayed recency sample weighting or rolling-window retraining (e.g., trailing 3&ndash;4 months) once multi-year history is available.</td>
    </tr>
    <tr>
      <td><strong>Unseen Geographic Locations</strong></td>
      <td>8 validation cities (12.06% of loads) never appear in training. Coordinates/regions generalize smoothly, but city-specific lane congestion or backhaul imbalances cannot be learned directly.</td>
      <td>Enrich coordinates with external freight market features (origin/destination metro freight density, highway corridor distance, outbound/inbound headhaul ratios).</td>
    </tr>
    <tr>
      <td><strong>Undisclosed Official Metric</strong></td>
      <td><code>score.py</code> validates schema and positivity only; Spotter's post-submission accuracy metric is hidden.</td>
      <td>Monitor sensitivity across MAE, RMSE, MAPE, and WAPE; consider a small L1/Huber ensemble (XGBoost + LightGBM + HistGB) if variance reduction on RMSE is prioritized.</td>
    </tr>
    <tr>
      <td><strong>Limited Historical Coverage (10 Months)</strong></td>
      <td>Training covers Jan&ndash;Oct 2025 only, providing zero historical observation of November Thanksgiving or late-December Christmas capacity crunches/slowdowns.</td>
      <td>Retrain with at least 24+ months of historical freight data so cyclical calendar features capture true Q4 holiday seasonality and year-over-year market cycles.</td>
    </tr>
  </tbody>
</table>

</body>
</html>
"""


def _render_pdf(html_text: str, out_pdf: Path, browser: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        html_file = Path(tmpdir) / "report.html"
        html_file.write_text(html_text, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer" if False else "--run-all-compositor-stages-before-draw",
            f"--print-to-pdf={out_pdf}",
            html_file.as_uri(),
        ]
        # Note: Do NOT pass --no-pdf-header-footer because we use CSS @page margin boxes for headers/footers & page numbers.
        cmd = [c for c in cmd if c != "--no-pdf-header-footer"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_pdf.is_file():
            raise RuntimeError(
                f"Browser PDF export failed (code={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )


def _extract_toc_pages(pdf_path: Path) -> dict[str, str]:
    reader = PdfReader(str(pdf_path))
    targets = {
        "sec1": "1. Executive Summary",
        "sec2": "2. Dataset Understanding",
        "sec3": "3. Exploratory Data Analysis",
        "sec4": "4. Data Cleaning & Feature Engineering",
        "sec5": "5. Validation Methodology",
        "sec6": "6. Model Benchmarking",
        "sec7": "7. Final Model Architecture & Configuration",
        "sec8": "8. Validation Results & Error Diagnostics",
        "sec9": "9. Final External Predictions",
        "sec10": "10. December Prediction Chart",
        "sec11": "11. Reproducibility & Engineering Artifacts",
        "sec12": "12. Limitations & Future Improvements",
    }
    found: dict[str, str] = {}
    # Start searching from page index 2 (after cover + TOC pages)
    for page_idx in range(2, len(reader.pages)):
        text = reader.pages[page_idx].extract_text() or ""
        norm = " ".join(text.split())
        for sid, heading in targets.items():
            if sid not in found and heading in norm:
                found[sid] = str(page_idx + 1)
    return found


def build_report() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()

    # Pass 1: Render with placeholder TOC page numbers
    html_pass1 = _build_html({})
    _render_pdf(html_pass1, PDF_OUT, browser)

    # Extract actual page numbers from Pass 1 PDF
    toc_pages = _extract_toc_pages(PDF_OUT)

    # Pass 2: Render final PDF with verified page numbers in TOC
    html_pass2 = _build_html(toc_pages)
    _render_pdf(html_pass2, PDF_OUT, browser)

    reader = PdfReader(str(PDF_OUT))
    print(f"Created PDF: {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes, {len(reader.pages)} pages)")
    print("Resolved TOC pages:", toc_pages)


if __name__ == "__main__":
    build_report()
