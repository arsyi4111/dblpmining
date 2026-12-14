import ast
import json
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION: Update paths to match your local setup
# ==============================================================================
CACHE_PATH = "mined_conferences_2026.json"
CSV_PATH = "tx_author_year.csv"
ANCHOR_CONFERENCE = "NeurIPS"
RECENT_YEARS = [2023, 2024, 2025]
MIN_SUPPORT = 0.001
PORT = 8501

# ==============================================================================
# LOCKED PREVIOUS CAMPAIGN BASELINE (Determines fixed P_hire)
# ==============================================================================
ANCHOR_PROFIT = 1_500_000_000       # Rp 1,500,000,000
ANCHOR_FIXED_COST = 900_000_000     # Rp 900,000,000 (Tier 1)
ANCHOR_VAR_COST = 30_000            # Rp 30,000 / attendee (Rp 924,390,000 total at N=30,813)
ANCHOR_HIRE_FEE = 300_000_000       # Rp 300,000,000 / hire


def prompt_float(prompt_text: str, default: float) -> float:
    raw = input(f"{prompt_text} [default: {default:,.0f}]: ").strip().replace(",", "").replace("_", "")
    if not raw:
        return float(default)
    return float(raw)


def load_and_mine(csv_path: str):
    cache_file = Path(CACHE_PATH)
    if cache_file.exists():
        print(f"\n[1/2] Loading cached conference data from '{CACHE_PATH}' (instant mode)...")
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return int(cached["anchor_n"]), cached["venues"]

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find '{CACHE_PATH}' or '{csv_path}'. Please update CSV_PATH."
        )

    print(f"\n[1/4] Cache not found. Loading transactional database from '{csv_path}'...")
    tx_author_year = pd.read_csv(path)
    tx_author_year["items"] = tx_author_year["items"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )

    tx_recent = tx_author_year[tx_author_year["year"].isin(RECENT_YEARS)].copy()
    exploded_recent = tx_recent[["year", "items"]].explode("items")
    years_active = exploded_recent.groupby("items")["year"].nunique()
    yearly_confs = set(years_active[years_active == len(RECENT_YEARS)].index)

    tx_recent["items"] = tx_recent["items"].apply(
        lambda items: [c for c in items if c in yearly_confs]
    )
    tx_recent = tx_recent[tx_recent["items"].str.len() > 0].reset_index(drop=True)
    n_tx = len(tx_recent)
    min_count = MIN_SUPPORT * n_tx

    print(f"[2/4] Mining 1-itemsets & 2-itemsets across {n_tx:,} author-year transactions...")
    single_counts = Counter()
    for items in tx_recent["items"]:
        single_counts.update(items)

    valid_items = {k for k, v in single_counts.items() if v >= min_count}

    pair_counts = Counter()
    for items in tx_recent["items"]:
        filtered = sorted(c for c in items if c in valid_items)
        if len(filtered) >= 2:
            pair_counts.update(combinations(filtered, 2))

    overlap_map = {}
    for item in valid_items:
        if item == ANCHOR_CONFERENCE:
            continue
        pair_key = tuple(sorted((item, ANCHOR_CONFERENCE)))
        pair_cnt = pair_counts.get(pair_key, 0)
        overlap_map[item] = (pair_cnt / single_counts[item]) if pair_cnt >= min_count else 0.0

    print("[3/4] Forecasting candidate headcounts (OLS trend with 3-yr floor guardrail)...")
    exploded_yearly = tx_recent[["year", "items"]].explode("items")
    annual_counts = (
        exploded_yearly.groupby(["items", "year"])
        .size()
        .unstack(fill_value=0)[RECENT_YEARS]
    )

    years_arr = np.array(RECENT_YEARS, dtype=float)

    def forecast_next(row):
        y = row.values.astype(float)
        slope, intercept = np.polyfit(years_arr, y, 1)
        pred = intercept + slope * 2026.0
        return int(round(max(pred, y.mean()))) if slope > 0 else int(round(y.mean()))

    anchor_n = int(forecast_next(annual_counts.loc[ANCHOR_CONFERENCE]))

    venues_data = []
    for conf in sorted(valid_items):
        if conf == ANCHOR_CONFERENCE:
            continue
        row = annual_counts.loc[conf]
        venues_data.append({
            "conf_B": conf,
            "N_2023": int(row[2023]),
            "N_2024": int(row[2024]),
            "N_2025": int(row[2025]),
            "N_B": int(forecast_next(row)),
            "overlap": round(float(overlap_map.get(conf, 0.0)), 6),
        })

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(
            {"anchor_name": ANCHOR_CONFERENCE, "anchor_n": anchor_n, "venues": venues_data},
            f,
            indent=2,
        )
    print(f"Saved '{CACHE_PATH}' — subsequent runs will skip CSV parsing.")

    return anchor_n, venues_data


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>2027 Campaign Investment Simulator</title>
  <style>
    :root {
      --bg: #d0dfff;
      --surface: #ffffff;
      --surface-2: #f4f5f7;
      --surface-3: #eef1f8;
      --border: #dfe4f2;
      --border-strong: #c9d2ea;
      --text: #141223;
      --muted: #5c5b73;
      --accent: #6631fc;
      --accent-hover: #5527d9;
      --accent-tint: #ece8ff;
      --go: #0f7a58;
      --go-bg: #e3f4ee;
      --skip: #c2413a;
      --skip-bg: #fbe9e7;
      --t1: #b45f16;
      --t1-bg: #fff1e2;
      --t2: #6631fc;
      --t2-bg: #ece8ff;
      --t3: #5c5b73;
      --t3-bg: #eef0f5;
      --radius-lg: 12px;
      --radius-md: 10px;
      --radius-sm: 10px;
      --shadow: 0 1px 2px rgba(20, 18, 35, 0.06);
    }
    * { box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body {
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: clamp(16px, 3vw, 34px);
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }
    ::selection { background: rgba(102, 49, 252, 0.18); }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #c2cce8; border-radius: 999px; border: 2px solid transparent; background-clip: content-box; }
    ::-webkit-scrollbar-thumb:hover { background: #a9b6da; background-clip: content-box; }
    .container { max-width: 1240px; margin: 0 auto; }

    .page-header { margin-bottom: 24px; }
    h1 {
      font-size: clamp(1.5rem, 2.6vw, 2.05rem);
      line-height: 1.2; letter-spacing: -0.02em; margin: 0 0 10px;
      color: var(--text);
    }
    .meta-row {
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px;
      color: var(--muted); font-size: 0.86rem;
    }
    .meta-row strong { color: var(--text); font-weight: 600; }
    .meta-row .sep { width: 1px; height: 13px; background: var(--border-strong); }

    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; margin-bottom: 24px; }

    .card {
      position: relative;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 20px;
      min-width: 0;
      box-shadow: var(--shadow);
      transition: border-color 0.15s ease;
    }
    .card:hover { border-color: var(--border-strong); }
    .card h2 {
      font-size: 0.8rem; color: var(--accent); margin: 0 0 12px;
      text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700;
    }
    .kpi { font-size: clamp(1.5rem, 2.1vw, 1.9rem); font-weight: 700; letter-spacing: -0.01em; margin: 2px 0 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 0.85rem; color: var(--muted); line-height: 1.55; }

    .lock-banner {
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px;
      background: var(--surface-3);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-md);
      padding: 11px 14px; margin-bottom: 16px;
      font-size: 0.82rem; color: var(--muted);
    }
    .lock-banner strong { color: var(--text); font-weight: 600; }
    .lock-pill {
      background: var(--accent-tint); color: var(--accent);
      font-weight: 700; font-size: 0.72rem; padding: 3px 8px;
      border-radius: 6px; letter-spacing: 0.04em; text-transform: uppercase;
    }

    .var-section {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      margin-bottom: 14px;
    }
    .var-section-title {
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text);
      margin: 0 0 12px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .var-section-title span.tag {
      font-size: 0.68rem;
      padding: 2px 7px;
      border-radius: 5px;
      font-weight: 700;
    }
    .tag-target { background: var(--accent-tint); color: var(--accent); }
    .tag-rev { background: var(--go-bg); color: var(--go); }
    .tag-cost { background: var(--t1-bg); color: var(--t1); }

    .control-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: end; }
    .control-group { display: flex; flex-direction: column; gap: 7px; min-width: 175px; flex: 1 1 175px; }
    label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
    select, input[type="number"] {
      width: 100%; height: 42px;
      background: var(--surface); color: var(--text);
      border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
      padding: 8px 12px; font-size: 0.92rem; font-variant-numeric: tabular-nums;
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }
    select:hover, input[type="number"]:hover { border-color: #a9b6da; }
    select:focus-visible, input[type="number"]:focus-visible {
      outline: none; border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(102, 49, 252, 0.16);
    }
    select {
      appearance: none; -webkit-appearance: none; cursor: pointer; padding-right: 34px;
      background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8' fill='none'><path d='M1 1.5L6 6.5L11 1.5' stroke='%235c5b73' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/></svg>");
      background-repeat: no-repeat; background-position: right 13px center;
    }
    select option { background: var(--surface); color: var(--text); }

    .tier-banner {
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 11px 14px; margin-bottom: 16px;
      font-size: 0.82rem; color: var(--muted);
    }
    .tier-banner strong { color: var(--text); font-weight: 600; margin-right: 2px; }
    .tier-chip {
      display: inline-flex; align-items: center;
      padding: 3px 9px; border-radius: 6px;
      font-size: 0.74rem; font-weight: 600; white-space: nowrap;
      border: 1px solid transparent;
    }
    .tier-1 { color: var(--t1); background: var(--t1-bg); }
    .tier-2 { color: var(--t2); background: var(--t2-bg); }
    .tier-3 { color: var(--t3); background: var(--t3-bg); }

    .sim-box {
      background: var(--surface-2);
      border: 1px solid var(--border); border-radius: var(--radius-lg);
      padding: clamp(16px, 2vw, 20px);
    }
    .sim-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }
    .sim-title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .sim-title { font-size: clamp(1.1rem, 1.6vw, 1.3rem); font-weight: 700; letter-spacing: -0.01em; }
    .sim-hist { color: var(--muted); font-size: 0.85rem; font-variant-numeric: tabular-nums; }
    .badge {
      display: inline-flex; align-items: center;
      padding: 5px 12px; border-radius: 8px;
      font-weight: 700; font-size: 0.78rem; letter-spacing: 0.02em;
      border: 1px solid transparent; white-space: nowrap;
    }
    .badge-go { background: var(--go-bg); color: var(--go); border-color: #c3e7da; }
    .badge-skip { background: var(--skip-bg); color: var(--skip); border-color: #f0cdc9; }
    .badge-tier {
      display: inline-flex; align-items: center;
      padding: 3px 9px; border-radius: 6px;
      font-size: 0.74rem; font-weight: 600;
    }

    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .metric-item {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px 14px;
    }
    /* Highlight the two final outcome cards (EV and ROI) at the end of Row 2 */
    .metrics-grid .metric-item.outcome-ev {
      background: var(--accent-tint);
      border-color: #d3c7ff;
    }
    .metrics-grid .metric-item.outcome-roi {
      background: var(--surface-3);
      border-color: var(--border-strong);
    }
    .metric-label { font-size: 0.72rem; color: var(--muted); font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }
    .metric-val { font-size: 1.08rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .metric-sub { font-size: 0.78rem; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
    @media (max-width: 960px) { .metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 540px) { .metrics-grid { grid-template-columns: 1fr; } }

    .table-wrap { overflow-x: auto; }
      table {
        width: 100%;
        min-width: 520px;
        border-collapse: collapse;
        font-size: 0.83rem;
        font-variant-numeric: tabular-nums;
      }
      th, td {
        padding: 8px 8px;
        text-align: right;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
      }
      th:first-child, td:first-child {
        text-align: left;
        white-space: normal;
        max-width: 165px;
      }
      thead th {
        position: sticky; top: 0; z-index: 1;
        background: var(--surface-2); color: var(--muted);
        font-weight: 700; font-size: 0.7rem; letter-spacing: 0.05em; text-transform: uppercase;
      }
      tbody tr { transition: background 0.12s ease; cursor: pointer; }
      tbody tr:nth-child(even) { background: #fafbfe; }
      tbody tr:hover { background: #f7f5ff; }
      tbody tr:last-child td { border-bottom: none; }
      .status-pill {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 5px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.04em;
      }
      .status-go { background: var(--go-bg); color: var(--go); }
      .status-skip { background: var(--skip-bg); color: var(--skip); }

    @media (max-width: 1080px) { .grid-2 { grid-template-columns: 1fr; } }
    @media (max-width: 720px) {
      .grid-3 { grid-template-columns: 1fr; }
      .control-group { flex: 1 1 100%; min-width: 100%; }
      .metrics-grid { grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); }
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="page-header">
      <h1>2027 Campaign Investment Simulator</h1>
      <div class="meta-row">
        <span>Anchor Campaign: <strong id="anchor-name"></strong></span>
        <span class="sep" aria-hidden="true"></span>
        <span>Anchor Pool: <strong id="anchor-n"></strong> candidates</span>
      </div>
    </header>

    <div class="grid-3">
      <div class="card">
        <h2>1. Previous Event Summary</h2>
        <div class="kpi" id="kpi-phire">-</div>
        <div class="kpi-sub" id="kpi-rc">-</div>
      </div>
      <div class="card">
        <h2>2. Gate 1: Next-Event Overlap Ceiling</h2>
        <div class="kpi" id="kpi-max-ov">-</div>
        <div class="kpi-sub" id="kpi-min-new">-</div>
      </div>
      <div class="card">
        <h2>3. Gate 2: Next-Event Min Crowd (0% overlap)</h2>
        <div class="kpi" id="kpi-min-n">-</div>
        <div class="kpi-sub" id="kpi-go-count">-</div>
      </div>
    </div>

    <div class="card" style="margin-bottom: 24px;">
      <h2>Next Conference Forecast Parameters (2027)</h2>

      <div class="lock-banner">
        <span class="lock-pill">Anchor Locked</span>
        <span>Profit: <strong id="lock-profit">-</strong></span>
        <span>Fixed Cost: <strong id="lock-fixed">-</strong></span>
        <span>Var Cost: <strong id="lock-var">-</strong></span>
        <span>Recruit Fee: <strong id="lock-fee">-</strong></span>
      </div>

      <!-- SELECT TARGET CONFERENCE -->
      <div class="var-section">
        <div class="var-section-title">
          <span>Select Target Conference</span>
          <span class="tag tag-target">Venue Selection</span>
        </div>
        <div class="control-row">
          <div class="control-group">
            <label for="conf-select">Select Target Conference</label>
            <select id="conf-select"></select>
          </div>
        </div>
      </div>

      <!-- REVENUE VARIABLE -->
      <div class="var-section">
        <div class="var-section-title">
          <span>Revenue Variable</span>
          <span class="tag tag-rev">Pricing Strategy</span>
        </div>
        <div class="control-row">
          <div class="control-group">
            <label for="sel-fee">Hire Fee (Rp / Hire)</label>
            <select id="sel-fee">
              <option value="150000000">Rp 150,000,000</option>
              <option value="200000000">Rp 200,000,000</option>
              <option value="250000000">Rp 250,000,000</option>
              <option value="300000000" selected>Rp 300,000,000 (Baseline)</option>
              <option value="350000000">Rp 350,000,000</option>
              <option value="400000000">Rp 400,000,000</option>
              <option value="500000000">Rp 500,000,000</option>
              <option value="custom">Custom Amount...</option>
            </select>
          </div>
          <div class="control-group" id="custom-fee-wrap" style="display: none;">
            <label for="inp-fee-custom">Custom Hire Fee (Rp / Hire)</label>
            <input type="number" id="inp-fee-custom" step="10000000" value="300000000" />
          </div>
        </div>
      </div>

      <!-- COST VARIABLE -->
      <div class="var-section">
        <div class="var-section-title">
          <span>Cost Variable</span>
          <span class="tag tag-cost">Cost Simulation</span>
        </div>
        <div class="control-row">
          <div class="control-group">
            <label for="inp-var">Next Variable Cost (Rp / visitor)</label>
            <input type="number" id="inp-var" step="5000" />
          </div>
          <div class="control-group">
            <label for="inp-fixed-t1">Tier 1 (>15k) Sponsorship Cost (Rp)</label>
            <input type="number" id="inp-fixed-t1" step="50000000" />
          </div>
          <div class="control-group">
            <label for="inp-fixed-t2">Tier 2 (5k–15k) Sponsorship Cost (Rp)</label>
            <input type="number" id="inp-fixed-t2" step="50000000" />
          </div>
          <div class="control-group">
            <label for="inp-fixed-t3">Tier 3 (<5k) Sponsorship Cost (Rp)</label>
            <input type="number" id="inp-fixed-t3" step="10000000" />
          </div>
        </div>
      </div>

      <div class="tier-banner">
        <strong>Tiered Booth Pricing Rule:</strong>
        <span class="tier-chip tier-1">Tier 1 · N > 15,000 - Flagship Conference</span>
        <span class="tier-chip tier-2">Tier 2 · 5,000–15,000 - Major Conference</span>
        <span class="tier-chip tier-3">Tier 3 · N < 5,000 - Niche / Regional</span>
      </div>

      <div class="sim-box">
        <div class="sim-header">
          <div class="sim-title-wrap">
            <span class="sim-title" id="sim-title">-</span>
            <span class="badge-tier" id="sim-tier">-</span>
            <span class="sim-hist" id="sim-hist">-</span>
          </div>
          <span class="badge" id="sim-badge">-</span>
        </div>
        <div class="metrics-grid">
          <!-- Row 1: Talent Funnel -->
          <div class="metric-item">
            <div class="metric-label">1. Forecasted Crowd (N)</div>
            <div class="metric-val" id="sim-n">-</div>
            <div class="metric-sub" id="sim-tier-sub">-</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">2. Overlap w/ Anchor</div>
            <div class="metric-val" id="sim-ov">-</div>
            <div class="metric-sub" id="sim-ov-sub">-</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">3. Net-New Pool (N_new)</div>
            <div class="metric-val" id="sim-nnew">-</div>
            <div class="metric-sub" id="sim-nnew-sub">-</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">4. Expected Hires</div>
            <div class="metric-val" id="sim-hires">-</div>
            <div class="metric-sub" id="sim-hires-sub">-</div>
          </div>

          <!-- Row 2: P&L Equation (Revenue - Cost = EV -> ROI) -->
          <div class="metric-item">
            <div class="metric-label">5. Expected Revenue</div>
            <div class="metric-val" id="sim-rev">-</div>
            <div class="metric-sub" id="sim-rev-sub">-</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">6. Total Booth Cost</div>
            <div class="metric-val" id="sim-cost">-</div>
            <div class="metric-sub" id="sim-cost-sub">-</div>
          </div>
          <div class="metric-item outcome-ev">
            <div class="metric-label">7. Expected Net Profit (EV)</div>
            <div class="metric-val" id="sim-ev">-</div>
            <div class="metric-sub">Revenue - Total Cost</div>
          </div>
          <div class="metric-item outcome-roi">
            <div class="metric-label">8. Expected ROI</div>
            <div class="metric-val" id="sim-roi">-</div>
            <div class="metric-sub">Net Profit ÷ Total Cost</div>
          </div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Top 10 Best Prospects (Highest EV)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Conference</th><th>Tier</th><th>N</th><th>Overlap</th><th>N_new</th><th>EV (Rp)</th><th>ROI</th><th>Status</th></tr></thead>
            <tbody id="top10-body"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Bottom 10 Worst Prospects (Lowest EV)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Conference</th><th>Tier</th><th>N</th><th>Overlap</th><th>N_new</th><th>EV (Rp)</th><th>ROI</th><th>Status</th></tr></thead>
            <tbody id="bot10-body"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
    const fmtRp = (n) => {
      const rounded = Math.round(n);
      return (rounded < 0 ? "-Rp " : "Rp ") + Math.abs(rounded).toLocaleString("en-US");
    };
    const fmtPct = (x) => (x * 100).toFixed(2) + "%";

    // Fixed Anchor Calibration (computed once, never affected by next-event inputs)
    const ANCHOR = PAYLOAD.anchor_baseline;
    const ANCHOR_VAR_TOTAL = PAYLOAD.anchor_n * ANCHOR.var_cost;
    const FIXED_RC_A = (ANCHOR.profit + ANCHOR.fixed_cost + ANCHOR_VAR_TOTAL) / ANCHOR.hire_fee;
    const FIXED_P_HIRE = FIXED_RC_A / PAYLOAD.anchor_n;

    document.getElementById("anchor-name").textContent = PAYLOAD.anchor_name;
    document.getElementById("anchor-n").textContent = fmtInt(PAYLOAD.anchor_n);

    document.getElementById("kpi-phire").textContent = (FIXED_P_HIRE * 100).toFixed(4) + "% Recruited Rate";
    document.getElementById("kpi-rc").textContent =
      `Fixed baseline: ${FIXED_RC_A.toFixed(2)} hires out of ${fmtInt(PAYLOAD.anchor_n)}`;

    document.getElementById("lock-profit").textContent = fmtRp(ANCHOR.profit);
    document.getElementById("lock-fixed").textContent = fmtRp(ANCHOR.fixed_cost);
    document.getElementById("lock-var").textContent = `${fmtRp(ANCHOR.var_cost)}/head (${fmtRp(ANCHOR_VAR_TOTAL)})`;
    document.getElementById("lock-fee").textContent = fmtRp(ANCHOR.hire_fee);

    // Initialize Hire Fee dropdown & Cost inputs
    const selFee = document.getElementById("sel-fee");
    const inpFeeCustom = document.getElementById("inp-fee-custom");
    const defaultFeeStr = String(Math.round(PAYLOAD.next_defaults.fee_per_hire));
    if ([...selFee.options].some((o) => o.value === defaultFeeStr)) {
      selFee.value = defaultFeeStr;
    } else {
      selFee.value = "custom";
      inpFeeCustom.value = PAYLOAD.next_defaults.fee_per_hire;
      document.getElementById("custom-fee-wrap").style.display = "flex";
    }

    document.getElementById("inp-var").value = PAYLOAD.next_defaults.var_cost;
    document.getElementById("inp-fixed-t1").value = PAYLOAD.next_defaults.fixed_t1;
    document.getElementById("inp-fixed-t2").value = PAYLOAD.next_defaults.fixed_t2;
    document.getElementById("inp-fixed-t3").value = PAYLOAD.next_defaults.fixed_t3;

    let rankedVenues = [];

    function getTierInfo(n, t1, t2, t3) {
      if (n > 15000) return { label: "Tier 1 (>15k)", short: "T1", fixed: t1 };
      if (n >= 5000) return { label: "Tier 2 (5k–15k)", short: "T2", fixed: t2 };
      return { label: "Tier 3 (<5k)", short: "T3", fixed: t3 };
    }

    function getActiveHireFee() {
      if (selFee.value === "custom") {
        return Number(inpFeeCustom.value) || 0;
      }
      return Number(selFee.value) || 0;
    }

    function recalcNextEvent() {
      const nextFee = getActiveHireFee();
      const nextVarCost = Number(document.getElementById("inp-var").value) || 0;
      const fixedT1 = Number(document.getElementById("inp-fixed-t1").value) || 0;
      const fixedT2 = Number(document.getElementById("inp-fixed-t2").value) || 0;
      const fixedT3 = Number(document.getElementById("inp-fixed-t3").value) || 0;

      // Uses locked FIXED_P_HIRE; inputs only affect next-event forecast
      const revPerNew = FIXED_P_HIRE * nextFee;
      const marginZeroOv = revPerNew - nextVarCost;
      const maxOv = revPerNew > nextVarCost ? (1 - nextVarCost / revPerNew) : 0;

      const minNT1 = marginZeroOv > 0 ? Math.ceil(fixedT1 / marginZeroOv) : Infinity;
      const minNT2 = marginZeroOv > 0 ? Math.ceil(fixedT2 / marginZeroOv) : Infinity;
      const minNT3 = marginZeroOv > 0 ? Math.ceil(fixedT3 / marginZeroOv) : Infinity;

      rankedVenues = PAYLOAD.venues.map((v) => {
        const tier = getTierInfo(v.N_B, fixedT1, fixedT2, fixedT3);
        const nEx = Math.round(v.N_B * v.overlap);
        const nNew = v.N_B - nEx;
        const rev = nNew * revPerNew;
        const varTotal = v.N_B * nextVarCost;
        const cost = tier.fixed + varTotal;
        const ev = rev - cost;
        const roi = cost > 0 ? (ev / cost) * 100 : 0;
        return { ...v, tier, nEx, nNew, rev, varTotal, cost, ev, roi, go: ev > 0 };
      }).sort((a, b) => b.ev - a.ev);

      const goCount = rankedVenues.filter((v) => v.go).length;

      document.getElementById("kpi-max-ov").textContent = fmtPct(maxOv);
      document.getElementById("kpi-min-new").textContent = `Min Net-New % required: ${fmtPct(1 - maxOv)}`;
      document.getElementById("kpi-min-n").textContent = isFinite(minNT2)
        ? `T1: ${fmtInt(minNT1)} | T2: ${fmtInt(minNT2)} | T3: ${fmtInt(minNT3)}`
        : "Unprofitable";
      document.getElementById("kpi-go-count").textContent = `${goCount} of ${rankedVenues.length} venues pass EV > 0 (GO)`;

      const sel = document.getElementById("conf-select");
      const currentVal = sel.value;
      sel.innerHTML = "";
      rankedVenues.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.conf_B;
        opt.textContent = `${v.conf_B} [${v.tier.short}] (EV: ${fmtRp(v.ev)})`;
        sel.appendChild(opt);
      });
      if (currentVal && rankedVenues.some((v) => v.conf_B === currentVal)) {
        sel.value = currentVal;
      }

      renderTable("top10-body", rankedVenues.slice(0, 10));
      renderTable("bot10-body", rankedVenues.slice(-10).reverse());
      renderSelected();
    }

    function renderTable(tbodyId, rows) {
      const tbody = document.getElementById(tbodyId);
      tbody.innerHTML = "";
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${r.conf_B}</strong></td>
          <td>${r.tier.short}</td>
          <td>${fmtInt(r.N_B)}</td>
          <td>${fmtPct(r.overlap)}</td>
          <td>${fmtInt(r.nNew)}</td>
          <td style="color:${r.go ? '#0f7a58' : '#c2413a'};font-weight:600;">${fmtRp(r.ev)}</td>
          <td>${r.roi.toFixed(1)}%</td>
          <td><span class="status-pill ${r.go ? 'status-go' : 'status-skip'}">${r.go ? 'GO' : 'SKIP'}</span></td>
        `;
        tr.onclick = () => {
          document.getElementById("conf-select").value = r.conf_B;
          renderSelected();
        };
        tbody.appendChild(tr);
      });
    }

    function renderSelected() {
        const chosen = document.getElementById("conf-select").value;
        const r = rankedVenues.find((v) => v.conf_B === chosen) || rankedVenues[0];
        if (!r) return;

        const nextFee = getActiveHireFee();
        const expHires = r.nNew * FIXED_P_HIRE;

        document.getElementById("sim-title").textContent = `${PAYLOAD.anchor_name} -> ${r.conf_B} (2027)`;
        const tierEl = document.getElementById("sim-tier");
        tierEl.textContent = r.tier.label;
        tierEl.className = "badge-tier tier-" + r.tier.short.charAt(1);
        document.getElementById("sim-hist").textContent = `(2023: ${fmtInt(r.N_2023)} | 2024: ${fmtInt(r.N_2024)} | 2025: ${fmtInt(r.N_2025)})`;
        const badge = document.getElementById("sim-badge");
        badge.textContent = r.go ? "GO (PROFITABLE)" : "SKIP (NET LOSS)";
        badge.className = "badge " + (r.go ? "badge-go" : "badge-skip");

        // Row 1: Talent Funnel
        document.getElementById("sim-n").textContent = fmtInt(r.N_B);
        document.getElementById("sim-tier-sub").textContent = r.tier.label;

        document.getElementById("sim-ov").textContent = fmtPct(r.overlap);
        document.getElementById("sim-ov-sub").textContent = `${fmtInt(r.nEx)} repeat authors`;

        document.getElementById("sim-nnew").textContent = fmtInt(r.nNew);
        document.getElementById("sim-nnew-sub").textContent = `${fmtPct(1 - r.overlap)} untapped pool`;

        document.getElementById("sim-hires").textContent = expHires.toFixed(2) + " hires";
        document.getElementById("sim-hires-sub").textContent = `@ ${(FIXED_P_HIRE * 100).toFixed(3)}% conv. rate`;

        // Row 2: P&L Equation
        document.getElementById("sim-rev").textContent = fmtRp(r.rev);
        document.getElementById("sim-rev-sub").textContent = `${expHires.toFixed(2)} × ${fmtRp(nextFee)}`;

        document.getElementById("sim-cost").textContent = fmtRp(r.cost);
        document.getElementById("sim-cost-sub").textContent = `Fixed: ${fmtRp(r.tier.fixed)} | Var: ${fmtRp(r.varTotal)}`;

        document.getElementById("sim-ev").textContent = fmtRp(r.ev);
        document.getElementById("sim-ev").style.color = r.go ? "#0f7a58" : "#c2413a";

        document.getElementById("sim-roi").textContent = r.roi.toFixed(2) + "%";
        document.getElementById("sim-roi").style.color = r.go ? "#0f7a58" : "#c2413a";
      }

    selFee.addEventListener("change", () => {
      document.getElementById("custom-fee-wrap").style.display =
        selFee.value === "custom" ? "flex" : "none";
      recalcNextEvent();
    });
    inpFeeCustom.addEventListener("input", recalcNextEvent);

    ["inp-var", "inp-fixed-t1", "inp-fixed-t2", "inp-fixed-t3"].forEach((id) => {
      document.getElementById(id).addEventListener("input", recalcNextEvent);
    });
    document.getElementById("conf-select").addEventListener("change", renderSelected);

    recalcNextEvent();
  </script>
</body>
</html>
"""


def main():
    print("=" * 68)
    print("  2027 CAMPAIGN INVESTMENT SIMULATOR (LOCKED ANCHOR BASELINE)")
    print("=" * 68)
    print(f"  Locked Anchor ({ANCHOR_CONFERENCE}): Profit Rp {ANCHOR_PROFIT:,.0f} | Fixed Rp {ANCHOR_FIXED_COST:,.0f} | Var Rp {ANCHOR_VAR_COST:,.0f}/head | Fee Rp {ANCHOR_HIRE_FEE:,.0f}")
    print("-" * 68)
    next_fee = prompt_float("Next Event Hire Fee per Recruited Candidate (Rp)", 300_000_000)
    next_var_cost = prompt_float("Next Event Variable Booth Cost per Visitor (Rp)", 30_000)
    fixed_t1 = prompt_float("Next Event Fixed Cost — Tier 1 (>15k attendees) (Rp)", 900_000_000)
    fixed_t2 = prompt_float("Next Event Fixed Cost — Tier 2 (5k-15k attendees) (Rp)", 540_000_000)
    fixed_t3 = prompt_float("Next Event Fixed Cost — Tier 3 (<5k attendees) (Rp)", 180_000_000)

    anchor_n, venues_data = load_and_mine(CSV_PATH)

    payload = {
        "anchor_name": ANCHOR_CONFERENCE,
        "anchor_n": anchor_n,
        "anchor_baseline": {
            "profit": ANCHOR_PROFIT,
            "fixed_cost": ANCHOR_FIXED_COST,
            "var_cost": ANCHOR_VAR_COST,
            "hire_fee": ANCHOR_HIRE_FEE,
        },
        "next_defaults": {
            "fee_per_hire": next_fee,
            "var_cost": next_var_cost,
            "fixed_t1": fixed_t1,
            "fixed_t2": fixed_t2,
            "fixed_t3": fixed_t3,
        },
        "venues": venues_data,
    }
    rendered_html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload))

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(rendered_html)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(rendered_html.encode("utf-8"))

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"\n[Done] Front-end dashboard running at {url} (Press Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()