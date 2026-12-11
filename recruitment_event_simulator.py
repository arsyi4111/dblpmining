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

    print("[3/4] Forecasting 2026 candidate headcounts (OLS trend with 3-yr floor guardrail)...")
    exploded_yearly = tx_recent[["year", "items"]].explode("items")
    annual_counts = (
        exploded_yearly.groupby(["items", "year"])
        .size()
        .unstack(fill_value=0)[RECENT_YEARS]
    )

    years_arr = np.array(RECENT_YEARS, dtype=float)

    def forecast_2026(row):
        y = row.values.astype(float)
        slope, intercept = np.polyfit(years_arr, y, 1)
        pred = intercept + slope * 2026.0
        return int(round(max(pred, y.mean()))) if slope > 0 else int(round(y.mean()))

    anchor_2026 = int(forecast_2026(annual_counts.loc[ANCHOR_CONFERENCE]))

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
            "N_B": int(forecast_2026(row)),
            "overlap": round(float(overlap_map.get(conf, 0.0)), 6),
        })

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(
            {"anchor_name": ANCHOR_CONFERENCE, "anchor_n": anchor_2026, "venues": venues_data},
            f,
            indent=2,
        )
    print(f"Saved '{CACHE_PATH}' — subsequent runs will skip CSV parsing.")

    return anchor_2026, venues_data


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Next Conference Recruitment Event Simulator (2026)</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --go: #10b981;
      --go-bg: rgba(16, 185, 129, 0.15);
      --skip: #ef4444;
      --skip-bg: rgba(239, 68, 68, 0.15);
    }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); margin: 0; padding: 24px; }
    .container { max-width: 1240px; margin: 0 auto; }
    h1 { font-size: 1.6rem; margin: 0 0 6px; }
    .subtitle { color: var(--muted); margin: 0 0 24px; font-size: 0.95rem; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; margin-bottom: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .card h2 { font-size: 0.95rem; color: var(--accent); margin: 0 0 12px; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi { font-size: 1.55rem; font-weight: 700; margin: 4px 0; }
    .kpi-sub { font-size: 0.84rem; color: var(--muted); line-height: 1.45; }
    .control-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: end; margin-bottom: 16px; }
    .control-group { display: flex; flex-direction: column; gap: 6px; min-width: 175px; }
    label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
    select, input[type="number"] {
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 0.93rem;
    }
    .tier-banner {
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.25);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 16px;
      font-size: 0.83rem;
      color: var(--muted);
    }
    .sim-box { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .sim-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px; }
    .badge { padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
    .badge-go { background: var(--go-bg); color: var(--go); border: 1px solid var(--go); }
    .badge-skip { background: var(--skip-bg); color: var(--skip); border: 1px solid var(--skip); }
    .badge-tier { background: rgba(56, 189, 248, 0.15); color: var(--accent); border: 1px solid var(--accent); font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; font-weight: 600; }
    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; }
    .metric-item { background: var(--card); padding: 10px 12px; border-radius: 8px; }
    .metric-label { font-size: 0.76rem; color: var(--muted); }
    .metric-val { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { padding: 8px 8px; text-align: right; border-bottom: 1px solid var(--border); }
    th:first-child, td:first-child { text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    tr:hover { background: rgba(56, 189, 248, 0.06); cursor: pointer; }
  </style>
</head>
<body>
  <div class="container">
    <h1>2026 Recruitment Booth Event Picker</h1>
    <p class="subtitle">Anchor Conference: <strong id="anchor-name"></strong> (2026 Forecasted Pool: <strong id="anchor-n"></strong> candidates)</p>

    <div class="grid-3">
      <div class="card">
        <h2>1. Calibrated Anchor Baseline</h2>
        <div class="kpi" id="kpi-phire">-</div>
        <div class="kpi-sub" id="kpi-rc">-</div>
      </div>
      <div class="card">
        <h2>2. Gate 1: Overlap Ceiling</h2>
        <div class="kpi" id="kpi-max-ov">-</div>
        <div class="kpi-sub" id="kpi-min-new">-</div>
      </div>
      <div class="card">
        <h2>3. Gate 2: Tiered Min Crowd (0% Ov)</h2>
        <div class="kpi" id="kpi-min-n">-</div>
        <div class="kpi-sub" id="kpi-go-count">-</div>
      </div>
    </div>

    <div class="card" style="margin-bottom: 24px;">
      <h2>Interactive Next Conference Simulator</h2>

      <div class="control-row">
        <div class="control-group" style="min-width: 240px;">
          <label for="conf-select">Select Next Conference (B)</label>
          <select id="conf-select"></select>
        </div>
        <div class="control-group">
          <label for="inp-profit">Prev Campaign Profit (Rp)</label>
          <input type="number" id="inp-profit" step="10000000" />
        </div>
        <div class="control-group">
          <label for="inp-fee">Hire Fee (Rp / hire)</label>
          <input type="number" id="inp-fee" step="500000" />
        </div>
        <div class="control-group">
          <label for="inp-var">Variable Cost (Rp / visitor)</label>
          <input type="number" id="inp-var" step="5000" />
        </div>
      </div>

      <div class="control-row">
        <div class="control-group">
          <label for="inp-fixed-t1">Next Fixed Cost: Tier 1 (&gt;15k) (Rp)</label>
          <input type="number" id="inp-fixed-t1" step="50000000" />
        </div>
        <div class="control-group">
          <label for="inp-fixed-t2">Next Fixed Cost: Tier 2 (5k–15k) (Rp)</label>
          <input type="number" id="inp-fixed-t2" step="50000000" />
        </div>
        <div class="control-group">
          <label for="inp-fixed-t3">Next Fixed Cost: Tier 3 (&lt;5k) (Rp)</label>
          <input type="number" id="inp-fixed-t3" step="10000000" />
        </div>
        <div class="control-group">
          <label for="inp-fixed-anchor">Anchor Fixed Cost (Rp)</label>
          <input type="number" id="inp-fixed-anchor" step="10000000" />
        </div>
      </div>

      <div class="tier-banner">
        <strong>Tiered Booth Pricing Rule:</strong>
        Tier 1 (<em>N &gt; 15,000</em>) = Flagship Mega-Venue |
        Tier 2 (<em>5,000 &le; N &le; 15,000</em>) = Major Conference |
        Tier 3 (<em>N &lt; 5,000</em>) = Niche / Regional Venue
      </div>

      <div class="sim-box">
        <div class="sim-header">
          <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <span style="font-size: 1.25rem; font-weight: 700;" id="sim-title">-</span>
            <span class="badge-tier" id="sim-tier">-</span>
            <span style="color: var(--muted); font-size: 0.88rem;" id="sim-hist">-</span>
          </div>
          <span class="badge" id="sim-badge">-</span>
        </div>
        <div class="metrics-grid">
          <div class="metric-item"><div class="metric-label">Expected Value (EV)</div><div class="metric-val" id="sim-ev">-</div></div>
          <div class="metric-item"><div class="metric-label">Forecasted Crowd (N)</div><div class="metric-val" id="sim-n">-</div></div>
          <div class="metric-item"><div class="metric-label">Overlap w/ Anchor</div><div class="metric-val" id="sim-ov">-</div></div>
          <div class="metric-item"><div class="metric-label">Net-New Pool (N_new)</div><div class="metric-val" id="sim-nnew">-</div></div>
          <div class="metric-item"><div class="metric-label">Tier Fixed Booth Cost</div><div class="metric-val" id="sim-fixed">-</div></div>
          <div class="metric-item"><div class="metric-label">Expected Revenue</div><div class="metric-val" id="sim-rev">-</div></div>
          <div class="metric-item"><div class="metric-label">Total Booth Cost (Fixed + Var)</div><div class="metric-val" id="sim-cost">-</div></div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Top 10 Best Prospects (Highest EV)</h2>
        <table>
          <thead><tr><th>Conference</th><th>Tier</th><th>N (2026)</th><th>Overlap</th><th>N_new</th><th>EV (Rp)</th><th>Status</th></tr></thead>
          <tbody id="top10-body"></tbody>
        </table>
      </div>
      <div class="card">
        <h2>Bottom 10 Worst Prospects (Lowest EV)</h2>
        <table>
          <thead><tr><th>Conference</th><th>Tier</th><th>N (2026)</th><th>Overlap</th><th>N_new</th><th>EV (Rp)</th><th>Status</th></tr></thead>
          <tbody id="bot10-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
    const fmtRp = (n) => "Rp " + Math.round(n).toLocaleString("en-US");
    const fmtPct = (x) => (x * 100).toFixed(2) + "%";

    document.getElementById("anchor-name").textContent = PAYLOAD.anchor_name;
    document.getElementById("anchor-n").textContent = fmtInt(PAYLOAD.anchor_n);
    document.getElementById("inp-profit").value = PAYLOAD.defaults.prev_profit;
    document.getElementById("inp-fee").value = PAYLOAD.defaults.fee_per_hire;
    document.getElementById("inp-var").value = PAYLOAD.defaults.var_cost;
    document.getElementById("inp-fixed-t1").value = PAYLOAD.defaults.fixed_t1;
    document.getElementById("inp-fixed-t2").value = PAYLOAD.defaults.fixed_t2;
    document.getElementById("inp-fixed-t3").value = PAYLOAD.defaults.fixed_t3;
    document.getElementById("inp-fixed-anchor").value = PAYLOAD.defaults.fixed_anchor;

    let rankedVenues = [];

    function getTierInfo(n, t1, t2, t3) {
      if (n > 15000) return { label: "Tier 1 (>15k)", short: "T1", fixed: t1 };
      if (n >= 5000) return { label: "Tier 2 (5k–15k)", short: "T2", fixed: t2 };
      return { label: "Tier 3 (<5k)", short: "T3", fixed: t3 };
    }

    function recalcAll() {
      const prevProfit = Number(document.getElementById("inp-profit").value) || 0;
      const fee = Number(document.getElementById("inp-fee").value) || 1;
      const baseFee = PAYLOAD.defaults.fee_per_hire || 1;
      const varCost = Number(document.getElementById("inp-var").value) || 0;

      const fixedT1 = Number(document.getElementById("inp-fixed-t1").value) || 0;
      const fixedT2 = Number(document.getElementById("inp-fixed-t2").value) || 0;
      const fixedT3 = Number(document.getElementById("inp-fixed-t3").value) || 0;
      const fixedAnchor = Number(document.getElementById("inp-fixed-anchor").value) || 0;

      // Anchor calibration (uses baseFee so live fee input scales EV directly)
      const rcA = (prevProfit + fixedAnchor + PAYLOAD.anchor_n * varCost) / fee;
      const pHire = rcA / PAYLOAD.anchor_n;
      const revPerNew = pHire * fee;
      const marginZeroOv = revPerNew - varCost;
      const maxOv = revPerNew > varCost ? (1 - varCost / revPerNew) : 0;

      const minNT1 = marginZeroOv > 0 ? Math.ceil(fixedT1 / marginZeroOv) : Infinity;
      const minNT2 = marginZeroOv > 0 ? Math.ceil(fixedT2 / marginZeroOv) : Infinity;
      const minNT3 = marginZeroOv > 0 ? Math.ceil(fixedT3 / marginZeroOv) : Infinity;

      rankedVenues = PAYLOAD.venues.map((v) => {
        const tier = getTierInfo(v.N_B, fixedT1, fixedT2, fixedT3);
        const nEx = Math.round(v.N_B * v.overlap);
        const nNew = v.N_B - nEx;
        const rev = nNew * pHire * fee;
        const varTotal = v.N_B * varCost;
        const cost = tier.fixed + varTotal;
        const ev = rev - cost;
        return { ...v, tier, nEx, nNew, rev, varTotal, cost, ev, go: ev > 0 };
      }).sort((a, b) => b.ev - a.ev);

      const goCount = rankedVenues.filter((v) => v.go).length;

      document.getElementById("kpi-phire").textContent = (pHire * 100).toFixed(3) + "% (P_hire)";
      document.getElementById("kpi-rc").textContent =
        `Recruited at ${PAYLOAD.anchor_name}: ${rcA.toFixed(1)} hires for ${fmtRp(prevProfit)} profit (Anchor Fixed: ${fmtRp(fixedAnchor)})`;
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
          <td style="color:${r.go ? '#10b981' : '#ef4444'};font-weight:600;">${fmtRp(r.ev)}</td>
          <td>${r.go ? 'GO' : 'SKIP'}</td>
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

      document.getElementById("sim-title").textContent = `${PAYLOAD.anchor_name} 2026 -> ${r.conf_B} 2026`;
      document.getElementById("sim-tier").textContent = r.tier.label;
      document.getElementById("sim-hist").textContent = `(2023: ${fmtInt(r.N_2023)} | 2024: ${fmtInt(r.N_2024)} | 2025: ${fmtInt(r.N_2025)})`;
      const badge = document.getElementById("sim-badge");
      badge.textContent = r.go ? "GO (PROFITABLE)" : "SKIP (NET LOSS)";
      badge.className = "badge " + (r.go ? "badge-go" : "badge-skip");

      document.getElementById("sim-ev").textContent = fmtRp(r.ev);
      document.getElementById("sim-ev").style.color = r.go ? "#10b981" : "#ef4444";
      document.getElementById("sim-n").textContent = fmtInt(r.N_B);
      document.getElementById("sim-ov").textContent = `${fmtPct(r.overlap)} (${fmtInt(r.nEx)} repeat)`;
      document.getElementById("sim-nnew").textContent = `${fmtInt(r.nNew)} (${fmtPct(1 - r.overlap)} new)`;
      document.getElementById("sim-fixed").textContent = fmtRp(r.tier.fixed);
      document.getElementById("sim-rev").textContent = fmtRp(r.rev);
      document.getElementById("sim-cost").textContent = `${fmtRp(r.cost)} (Var: ${fmtRp(r.varTotal)})`;
    }

    ["inp-profit", "inp-fee", "inp-var", "inp-fixed-t1", "inp-fixed-t2", "inp-fixed-t3", "inp-fixed-anchor"].forEach((id) => {
      document.getElementById(id).addEventListener("input", recalcAll);
    });
    document.getElementById("conf-select").addEventListener("change", renderSelected);

    recalcAll();
  </script>
</body>
</html>
"""


def main():
    print("=" * 68)
    print("  RECRUITMENT BOOTH EVENT PICKER — TIERED FIXED COST SETUP")
    print("=" * 68)
    prev_profit = prompt_float("Assumed Previous Campaign Profit (Rp)", 1_500_000_000)
    fee_per_hire = prompt_float("Hire Fee per Recruited Candidate (Rp)", 300_000_000)
    var_cost = prompt_float("Variable Booth Cost per Visitor (Rp)", 30_000)
    fixed_anchor = prompt_float("Anchor (NeurIPS) Fixed Booth Cost (Rp)", 900_000_000)
    fixed_t1 = prompt_float("Next Campaign Fixed Cost — Tier 1 (>15k attendees) (Rp)", 900_000_000)
    fixed_t2 = prompt_float("Next Campaign Fixed Cost — Tier 2 (5k-15k attendees) (Rp)", 540_000_000)
    fixed_t3 = prompt_float("Next Campaign Fixed Cost — Tier 3 (<5k attendees) (Rp)", 180_000_000)

    anchor_n, venues_data = load_and_mine(CSV_PATH)

    payload = {
        "anchor_name": ANCHOR_CONFERENCE,
        "anchor_n": anchor_n,
        "defaults": {
            "prev_profit": prev_profit,
            "fee_per_hire": fee_per_hire,
            "var_cost": var_cost,
            "fixed_anchor": fixed_anchor,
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