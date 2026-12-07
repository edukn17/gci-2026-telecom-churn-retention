import json
import sys
from pathlib import Path
from weasyprint import HTML

sys.path.insert(0, "/home/eduardo/Proyectos/RetoTokyo/scripts")
from update_dashboard import load_state, save_state

BASE = Path("/home/eduardo/Proyectos/RetoTokyo")
OUT_DIR = BASE / "outputs"
CHART_DIR = BASE / "dashboard/charts"

eda = json.loads((OUT_DIR / "eda_summary.json").read_text())
mod = json.loads((OUT_DIR / "model_results.json").read_text())
roi = json.loads((OUT_DIR / "roi_results.json").read_text())

models_sorted = sorted(mod["models"], key=lambda x: x["test_auc"], reverse=True)
best_m = models_sorted[0]
p1, p2, p3 = roi["proposals"]
s_cons, s_base, s_opt = roi["sensitivity"]
dec1 = mod["deciles"]["1"] * 100

def img(name):
    return f"file://{(CHART_DIR / name).resolve()}"

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  @page {{
    size: 254mm 142.875mm;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
    color: #0f172a;
    background: #ffffff;
  }}
  .slide {{
    width: 254mm;
    height: 142.875mm;
    padding: 8.5mm 12mm 10mm 12mm;
    position: relative;
    page-break-after: always;
    overflow: hidden;
    background: #ffffff;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .slide-cover {{
    background: linear-gradient(135deg, #0b192c 0%, #172554 65%, #1e3a8a 100%);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 16mm 18mm;
  }}
  .kicker {{
    font-size: 8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1d4ed8;
    margin-bottom: 1.5mm;
  }}
  .slide-title {{
    font-size: 13.8pt;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.25;
    padding-bottom: 2mm;
    border-bottom: 2px solid #0f172a;
    margin-bottom: 4mm;
  }}
  .row {{ display: flex; gap: 4.5mm; align-items: stretch; margin-bottom: 3.5mm; }}
  .col {{ flex: 1; }}
  .col-60 {{ flex: 1.42; }}
  .col-40 {{ flex: 1; }}
  .card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 3mm 3.8mm;
  }}
  .card-accent {{
    background: #eff6ff;
    border: 1px solid #93c5fd;
    border-left: 4px solid #1d4ed8;
    border-radius: 6px;
    padding: 3mm 3.8mm;
  }}
  .card-green {{
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    border-left: 4px solid #059669;
    border-radius: 6px;
    padding: 3mm 3.8mm;
  }}
  .card-red {{
    background: #fef2f2;
    border: 1px solid #fca5a5;
    border-left: 4px solid #dc2626;
    border-radius: 6px;
    padding: 3mm 3.8mm;
  }}
  .kpi-grid {{ display: flex; gap: 4mm; margin-bottom: 4mm; }}
  .kpi-box {{
    flex: 1;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1d4ed8;
    border-radius: 6px;
    padding: 2.8mm 3mm;
    text-align: center;
  }}
  .kpi-val {{ font-size: 16.5pt; font-weight: 800; color: #0f172a; }}
  .kpi-lbl {{ font-size: 7.5pt; color: #475569; text-transform: uppercase; font-weight: 700; margin-bottom: 0.8mm; }}
  .kpi-sub {{ font-size: 7.2pt; color: #64748b; margin-top: 0.8mm; }}
  h3 {{ font-size: 9.8pt; font-weight: 700; color: #0f172a; margin-bottom: 1.5mm; }}
  p, li {{ font-size: 8.5pt; line-height: 1.36; color: #1e293b; }}
  ul {{ padding-left: 4.2mm; }}
  li {{ margin-bottom: 1.1mm; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.9pt; }}
  th, td {{ padding: 1.6mm 2.2mm; border-bottom: 1px solid #cbd5e1; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #ffffff; font-weight: 700; font-size: 7.5pt; }}
  tr.win td {{ background: #ecfdf5; font-weight: 700; }}
  .chart {{ width: 100%; display: block; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; background: #fff; }}
  .footer {{
    position: absolute;
    bottom: 3.2mm;
    left: 12mm;
    right: 12mm;
    display: flex;
    justify-content: space-between;
    font-size: 7.3pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 1.4mm;
  }}
  .pill {{
    display: inline-block;
    padding: 0.5mm 1.8mm;
    border-radius: 999px;
    font-size: 6.9pt;
    font-weight: 700;
  }}
  .pill-green {{ background: #d1fae5; color: #065f46; }}
  .pill-blue {{ background: #dbeafe; color: #1e40af; }}
  .pill-amber {{ background: #fef3c7; color: #92400e; }}
  .pill-red {{ background: #fee2e2; color: #991b1b; }}
  code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; background: #e2e8f0; padding: 0.2mm 0.8mm; border-radius: 3px; }}
</style>
</head>
<body>

<!-- SLIDE 1: COVER -->
<div class="slide slide-cover">
  <div style="font-size:10pt; font-weight:700; letter-spacing:0.12em; color:#93c5fd; text-transform:uppercase; margin-bottom:5mm;">
    GCI World 2026 September · Final Assignment Business Proposal
  </div>
  <div style="font-size:25pt; font-weight:800; line-height:1.18; max-width:210mm; margin-bottom:6mm;">
    Value-Weighted Proactive Churn Retention for Telecom Company A
  </div>
  <div style="font-size:12pt; color:#cbd5e1; max-width:195mm; line-height:1.45; margin-bottom:12mm;">
    Turning Silent High-Value Customer Attrition into Measurable Profit via Machine Learning, SHAP Interpretability, and Tailored Retention Playbooks
  </div>
  <div style="display:flex; gap:6mm; border-top:1px solid rgba(255,255,255,0.25); padding-top:6mm; font-size:8.6pt; color:#e2e8f0;">
    <div><strong>Author (Omnicampus):</strong> edujmr17</div>
    <div><strong>Role:</strong> IT Consulting PoC Associate</div>
    <div><strong>Dataset:</strong> Telecom (100,000 Customers, 100 Features)</div>
    <div><strong>Date:</strong> November 28, 2026</div>
  </div>
</div>

<!-- SLIDE 2: EXECUTIVE SUMMARY -->
<div class="slide">
  <div class="kicker">01 · Executive Summary</div>
  <div class="slide-title">Targeting the Top 15% Value-at-Risk Customers Generates ${p3['net_profit']/1e6:.2f}M Net Profit ({p3['roi_pct']:.0f}% ROI)</div>
  <div class="kpi-grid">
    <div class="kpi-box" style="border-top-color:#dc2626;">
      <div class="kpi-lbl">Annual Revenue at Risk</div>
      <div class="kpi-val">${eda['annualized_rev_at_risk']/1e6:.1f}M</div>
      <div class="kpi-sub">49.6% churn · Top 50% ARPU = 72.7% of loss</div>
    </div>
    <div class="kpi-box" style="border-top-color:#1d4ed8;">
      <div class="kpi-lbl">Best Model (Holdout Test)</div>
      <div class="kpi-val">{best_m['test_auc']:.4f}</div>
      <div class="kpi-sub">ROC-AUC (Ensemble) · {dec1:.1f}% churn in Top 10%</div>
    </div>
    <div class="kpi-box" style="border-top-color:#059669;">
      <div class="kpi-lbl">12-Month Net Profit</div>
      <div class="kpi-val">${p3['net_profit']/1e6:.2f}M</div>
      <div class="kpi-sub">Cost: ${p3['total_cost']/1e6:.2f}M · ~{p3['saved_customers']:,} customers saved</div>
    </div>
    <div class="kpi-box" style="border-top-color:#059669;">
      <div class="kpi-lbl">Projected ROI (Base)</div>
      <div class="kpi-val">{p3['roi_pct']:.0f}%</div>
      <div class="kpi-sub">Conservative (10% save): ${s_cons['net_profit']/1e6:.2f}M ({s_cons['roi_pct']:.0f}% ROI)</div>
    </div>
  </div>
  <div class="row" style="height:76mm;">
    <div class="col card-red">
      <h3>1. Core Issue Identified</h3>
      <ul>
        <li>Company A loses <strong>$2.87M/month</strong> ($34.4M/yr) to churn, with <strong>72.7%</strong> concentrated in the top half of ARPU.</li>
        <li><strong>55.7%</strong> of customers never contact support ("silent churn"), making reactive call-center retention ineffective.</li>
        <li>Aging handsets (<code>eqpdays &ge; 365d</code>), usage decay (<code>change_mou &lt; 0</code>), and overage bill shock drive attrition.</li>
      </ul>
    </div>
    <div class="col card-accent">
      <h3>2. ML-Driven Proposal</h3>
      <ul>
        <li>Replace reactive/mass discounting with a <strong>Value-Weighted ML Retention Engine</strong> ranking customers by <em>P(churn) &times; 12m Margin</em>.</li>
        <li>Use <strong>SHAP explainability</strong> to route each Top-15% customer (15,000/yr) to a root-cause playbook: Plan Right-Sizing, Handset Upgrade, or Proactive VIP Check-in.</li>
      </ul>
    </div>
    <div class="col card-green">
      <h3>3. Verification &amp; Next Steps</h3>
      <ul>
        <li>Evaluated on an untouched <strong>20,000-customer holdout set</strong> (scaled to 100k base).</li>
        <li>Outperforms rule-based mass retention ({p1['roi_pct']:.0f}% ROI) and risk-only ML ({p2['roi_pct']:.0f}% ROI).</li>
        <li><strong>Next step:</strong> 90-day controlled A/B pilot (80% treatment / 20% holdout) to validate causal uplift before full rollout.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>2 / 15</span></div>
</div>

<!-- SLIDE 3: MARKET CONTEXT & DATASET OVERVIEW -->
<div class="slide">
  <div class="kicker">02 · Background &amp; Data Preparation</div>
  <div class="slide-title">In Mature Wireless Markets, Retaining High-Value Subscribers Is 5x Cheaper Than Acquisition</div>
  <div class="row">
    <div class="col card">
      <h3>Telecom Industry Context</h3>
      <ul>
        <li>Developed wireless penetration exceeds <strong>100%</strong>; sustainable growth depends on retaining high-ARPU subscribers rather than costly acquisition.</li>
        <li>Wireless Customer Acquisition Cost (CAC) ranges from <strong>$300–$450 per subscriber</strong> (marketing, device subsidies, onboarding).</li>
        <li>A <strong>5% improvement in retention</strong> boosts telecom profitability by 25–95% (Bain &amp; Company / Harvard Business Review).</li>
        <li>Proactive, ML-targeted retention on high-margin accounts is therefore Company A's highest-leverage profit opportunity.</li>
      </ul>
    </div>
    <div class="col card">
      <h3>Dataset Overview &amp; Cleaning (Client.csv + Record.csv)</h3>
      <table>
        <thead><tr><th style="width:28%;">Attribute</th><th>Details</th></tr></thead>
        <tbody>
          <tr><td><strong>Sample Size</strong></td><td>100,000 unique customers (1:1 join on <code>Customer_ID</code>)</td></tr>
          <tr><td><strong>Features</strong></td><td>100 raw columns (50 Client profile + 50 Usage/Billing)</td></tr>
          <tr><td><strong>Target</strong></td><td><code>churn</code> (49.56% churned vs. 50.44% retained)</td></tr>
          <tr><td><strong>Missingness</strong></td><td>43 cols with NaNs (demographics 22–49%); imputed inside CV</td></tr>
          <tr><td><strong>Anomalies</strong></td><td>133 negative <code>eqpdays</code> &amp; 5 negative <code>rev_Mean</code> &rarr; NaN</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="card-accent" style="margin-top:3mm;">
    <p><strong>PoC Framing Note:</strong> Because this PoC dataset is balanced (~50/50 churn vs. non-churn, typical of case-control sampling), we evaluate models with rank-order metrics (<strong>ROC-AUC, PR-AUC, Decile Lift</strong>) and stress-test financial ROI under conservative retention lift assumptions.</p>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>3 / 15</span></div>
</div>

<!-- SLIDE 4: INITIAL EDA — REVENUE CONCENTRATION -->
<div class="slide">
  <div class="kicker">03 · Initial EDA (Data Engineering Approach)</div>
  <div class="slide-title">Revenue Loss Is Heavily Skewed: Top 25% ARPU Accounts for 48.5% of All Churned Revenue</div>
  <img src="{img('01_churn_and_revenue_risk.png')}" class="chart" style="height:68mm; margin-bottom:3.5mm;" />
  <div class="row">
    <div class="col card">
      <h3>Key Financial Concentration Finding</h3>
      <p>While churn rates are similar across quartiles (48–53%), <strong>Q4 High-ARPU customers ($113.88/mo avg)</strong> represent <strong>$1.39M/month (48.5%)</strong> of total lost revenue. Together, <strong>Q3 + Q4 (Top 50%)</strong> account for <strong>72.7% ($2.09M/mo)</strong> of all revenue loss.</p>
    </div>
    <div class="col card-accent">
      <h3>Strategic Implication</h3>
      <p>Treating all churners equally wastes retention budget on low-margin Q1 accounts ($24/mo). An effective ML solution must optimize <strong>Expected Value at Risk (P(churn) &times; CLV)</strong>, not raw churn probability alone.</p>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>4 / 15</span></div>
</div>

<!-- SLIDE 5: FOCUSED EDA — 4 BEHAVIORAL DRIVERS & TENURE CONTROL -->
<div class="slide">
  <div class="kicker">04 · Focused EDA &amp; Statistical Verification</div>
  <div class="slide-title">Four Verified Behavioral Drivers Explain Customer Churn — Led by Handset Age</div>
  <div style="display:flex; gap:4.5mm; align-items:flex-start;">
    <div style="width:57%;">
      <img src="{img('02_four_drivers_verification.png')}" class="chart" style="width:100%; height:auto; max-height:101mm;" />
    </div>
    <div style="width:41%;">
      <img src="{img('03_tenure_x_eqpdays_heatmap.png')}" class="chart" style="width:100%; height:auto; max-height:48mm; margin-bottom:2.5mm;" />
      <div class="card" style="padding:2.5mm 3.2mm;">
        <h3 style="font-size:8.8pt; margin-bottom:1mm;">Verified Statistical Findings (p &lt; 10<sup>-10</sup>)</h3>
        <ul>
          <li style="font-size:7.6pt;"><strong>Aging Handset (<code>eqpdays</code>):</strong> Churners avg <strong>421d</strong> (med 366d) vs. <strong>363d</strong> (med 310d). In loyal 36m+ users, churn jumps from <strong>31.2%</strong> (&lt;6m) to <strong>60.3%</strong> (24m+).</li>
          <li style="font-size:7.6pt;"><strong>Usage Decay (<code>change_mou</code>):</strong> Churners drop <strong>-22.8 min</strong> vs. <strong>-5.3 min</strong> (4.3x steeper).</li>
          <li style="font-size:7.6pt;"><strong>Silent Churn (<code>custcare_Mean</code>):</strong> 55.7% make <strong>0 calls</strong> (51.8% churn; mean 1.60 vs 1.98).</li>
          <li style="font-size:7.6pt;"><strong>Bill Shock (<code>ovrrev_Mean</code>):</strong> Churners pay more overages ($14.29 vs $12.84); $60+ tier has $170 ARPU &amp; 53.7% churn.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>5 / 15</span></div>
</div>

<!-- SLIDE 6: CANDIDATE PROBLEMS -> CORE PROBLEM SELECTION -->
<div class="slide">
  <div class="kicker">05 · Problem Formulation (Issue-Driven Approach)</div>
  <div class="slide-title">Comparing 4 Candidate Issues Reveals High-Value Silent Churn as the Core Problem</div>
  <div style="display:flex; gap:4.5mm; align-items:flex-start;">
    <div style="width:55%;">
      <img src="{img('04_candidate_problems_comparison.png')}" class="chart" style="width:100%; height:auto; max-height:66mm; margin-bottom:3mm;" />
      <div class="card-green">
        <h3>Selected Core Problem Statement</h3>
        <p><strong>Company A loses $1.85M/month ($22.2M/yr) from mid-to-high ARPU customers who silently churn due to aging handsets (&ge;12m), unmonitored usage decay, or overage bill shock — without ever contacting customer support.</strong></p>
      </div>
    </div>
    <div style="width:43%;">
      <table>
        <thead><tr><th>Candidate Issue</th><th>Rev Lost</th><th>Actionability &amp; Verdict</th></tr></thead>
        <tbody>
          <tr><td><strong>A. Network Drops</strong><br>(Top 25% drop rate)</td><td>$0.76M/mo</td><td><span class="pill pill-red">Rejected</span><br>Weak churn lift (+2.4pp); slow, CapEx-heavy tower upgrades.</td></tr>
          <tr><td><strong>B. Overage Bill Shock</strong><br>(ovrrev &ge; $30)</td><td>$0.91M/mo</td><td><span class="pill pill-amber">Partial</span><br>Very high ARPU ($126), but covers only 13.9% of base.</td></tr>
          <tr><td><strong>C. Silent Churn Only</strong><br>(0 support calls)</td><td>$1.41M/mo</td><td><span class="pill pill-amber">Bottleneck</span><br>Operational channel gap, not a root trigger or value filter.</td></tr>
          <tr class="win"><td><strong>D. High-Value Aging Eqp / Decay / Overage</strong></td><td><strong>$1.85M/mo</strong></td><td><span class="pill pill-green">CORE ISSUE</span><br>Highest recoverable profit (64.5% of loss) + proactive ML.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>6 / 15</span></div>
</div>

<!-- SLIDE 7: BOTTLENECK ANALYSIS & K-MEANS SEGMENTATION -->
<div class="slide">
  <div class="kicker">06 · Operational Bottleneck &amp; Unsupervised Segmentation</div>
  <div class="slide-title">K-Means Segmentation Confirms Distinct Value Tiers Requiring Differentiated Actions</div>
  <div style="display:flex; gap:4.5mm; align-items:flex-start;">
    <div style="width:57%;">
      <img src="{img('05_kmeans_segments.png')}" class="chart" style="width:100%; height:auto; max-height:98mm;" />
    </div>
    <div style="width:41%;">
      <div class="card-red" style="margin-bottom:3mm;">
        <h3>Operational Bottleneck Identified</h3>
        <p>Current retention relies on <strong>inbound call-center saves</strong>. Because <strong>55.7%</strong> of customers never call support before cancelling, Company A only detects churn <em>after</em> cancellation — too late to intervene profitably.</p>
      </div>
      <div class="card">
        <h3>4 Customer Segments (K-Means, Session 11)</h3>
        <ul>
          <li><strong>VIP Heavy Users (N=5,464):</strong> $185 ARPU, $106 avg overage, 52% churn &rarr; <em>Plan Right-Sizing</em>.</li>
          <li><strong>High-Value Core (N=21,060):</strong> $86 ARPU, $824K/mo lost &rarr; <em>Proactive Upgrade / VIP Care</em>.</li>
          <li><strong>Long-Tenure Aging Eqp (N=26,495):</strong> 29m tenure, highest churn (54%) &rarr; <em>Handset Refresh</em>.</li>
          <li><strong>Budget Users (N=46,981):</strong> $41 ARPU &rarr; <em>Low-cost digital/automated nudges only</em>.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>7 / 15</span></div>
</div>

<!-- SLIDE 8: FEATURE ENGINEERING & ML PIPELINE -->
<div class="slide">
  <div class="kicker">07 · Feature Engineering &amp; Validation Architecture</div>
  <div class="slide-title">18 Leakage-Free Business Features Capture Usage Decay, Upgrade Gaps, and Bill Shock</div>
  <div class="row">
    <div class="col-60 card">
      <h3>Engineered Feature Groups (98 Raw &rarr; 116 Total)</h3>
      <table>
        <thead><tr><th style="width:22%;">Category</th><th style="width:40%;">Engineered Features</th><th>Business Hypothesis</th></tr></thead>
        <tbody>
          <tr><td><strong>Handset Lifecycle</strong></td><td><code>eqp_tenure_ratio</code>, <code>never_upgraded_flag</code>, <code>phones_per_year</code></td><td>Captures loyalty fatigue when handset age approaches full tenure.</td></tr>
          <tr><td><strong>Behavioral Decay</strong></td><td><code>mou_trend_3v6</code>, <code>rev_trend_3v6</code>, <code>mou_change_pct</code>, <code>mou_recent_vs_life</code></td><td>Detects silent disengagement 30–90 days before cancellation.</td></tr>
          <tr><td><strong>Billing Friction</strong></td><td><code>ovr_rev_share</code>, <code>mrc_to_rev_ratio</code>, <code>rev_per_mou</code></td><td>Quantifies relative bill shock vs. base monthly recurring charge.</td></tr>
          <tr><td><strong>Account Health</strong></td><td><code>active_line_ratio</code>, <code>dropped_lines</code>, <code>silent_user_flag</code>, <code>drop_blk_rate</code></td><td>Multi-line contraction and silent disengagement signals.</td></tr>
        </tbody>
      </table>
    </div>
    <div class="col-40 card-accent">
      <h3>Leakage-Free Validation Design</h3>
      <ul>
        <li><strong>Train / Holdout Split:</strong> 80% Train (80,000) / 20% Untouched Holdout Test (20,000), stratified by <code>churn</code>.</li>
        <li><strong>Cross-Validation:</strong> 5-Fold Stratified CV inside Train across all 5 model families.</li>
        <li><strong>Zero Leakage:</strong> Median imputation, scaling, and encoding fitted strictly inside training folds; <code>Customer_ID</code> excluded.</li>
        <li><strong>Business-Aligned Metrics:</strong> ROC-AUC, PR-AUC, and <strong>Decile Lift / Recall@Top20%</strong> (retention campaigns target top-ranked subsets, not 100% of users).</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>8 / 15</span></div>
</div>

<!-- SLIDE 9: MODEL EVALUATION & SELECTION -->
<div class="slide">
  <div class="kicker">08 · Model Evaluation &amp; Comparison</div>
  <div class="slide-title">GBDT Ensemble Achieves {best_m['test_auc']:.4f} Holdout AUC, Lifting Top-Decile Churn to {dec1:.1f}%</div>
  <table style="margin-bottom:3mm;">
    <thead>
      <tr><th>Model Family</th><th>5-Fold CV AUC</th><th>Holdout AUC</th><th>PR-AUC</th><th>Recall@Top20%</th><th>Lift@Top20%</th><th>Key Takeaway</th></tr>
    </thead>
    <tbody>
      {''.join([
        f"<tr class='{'win' if m['name']==best_m['name'] else ''}'>"
        f"<td>{m['name']}</td><td>{m['cv_auc']:.4f}</td><td>{m['test_auc']:.4f}</td>"
        f"<td>{m['test_prauc']:.4f}</td><td>{m['recall_top20']*100:.1f}%</td><td>{m['lift_top20']:.2f}x</td>"
        f"<td>{'Selected for production scoring' if m['name']==best_m['name'] else ('Linear baseline' if 'Logistic' in m['name'] else ('Native categoricals' if 'CatBoost' in m['name'] else ('Fast + TreeSHAP' if 'LightGBM' in m['name'] else ('Strong tabular GBDT' if 'XGBoost' in m['name'] else 'Bagging benchmark'))))}</td></tr>"
        for m in models_sorted
      ])}
    </tbody>
  </table>
  <img src="{img('06_roc_and_decile_lift.png')}" class="chart" style="height:56mm;" />
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>9 / 15</span></div>
</div>

<!-- SLIDE 10: SHAP INTERPRETABILITY -->
<div class="slide">
  <div class="kicker">09 · Model Interpretability (TreeSHAP)</div>
  <div class="slide-title">SHAP Confirms 7 Engineered Features in Top 15 — Translating Risk into Commercial Levers</div>
  <div style="display:flex; gap:4.5mm; align-items:flex-start;">
    <div style="width:57%;">
      <img src="{img('07_shap_summary.png')}" class="chart" style="width:100%; height:auto; max-height:99mm;" />
    </div>
    <div style="width:41%;">
      <div class="card" style="margin-bottom:3mm;">
        <h3>Why SHAP Matters for Business</h3>
        <p>Beyond predicting <em>who</em> will leave, SHAP reveals <strong>why</strong> each customer is at risk, letting CRM route them to the exact right retention offer.</p>
      </div>
      <div class="card-accent">
        <h3>Top SHAP Drivers &rarr; Commercial Actions</h3>
        <ul>
          <li><strong><code>eqpdays</code> (#1) &amp; <code>eqp_tenure_ratio</code> (#11):</strong> Old handsets sharply raise churn &rarr; <em>Handset Upgrade + 12m lock-in</em>.</li>
          <li><strong><code>mou_change_pct</code> (#2) &amp; <code>mou_recent_vs_life</code> (#4):</strong> Sudden usage drops signal silent defection &rarr; <em>Proactive VIP check-in</em>.</li>
          <li><strong><code>mrc_to_rev_ratio</code> (#6) &amp; <code>totmrc_Mean</code> (#10):</strong> Plan mismatch / overage shock &rarr; <em>Plan Right-Sizing</em>.</li>
          <li><strong><code>hnd_price</code> (#5) &amp; <code>asl_flag</code>:</strong> Spending limit protection lowers churn by 10pp &rarr; <em>Opt-in spend alerts</em>.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>10 / 15</span></div>
</div>

<!-- SLIDE 11: BUSINESS PROPOSAL ALTERNATIVES -->
<div class="slide">
  <div class="kicker">10 · Proposal Hypothesis &amp; Alternatives</div>
  <div class="slide-title">Comparing 3 Retention Strategies: Value-Weighted ML Turns a -$0.21M Loss into +$1.01M Profit</div>
  <table style="margin-bottom:3.5mm;">
    <thead>
      <tr><th>Proposal Alternative</th><th>Targeting Logic</th><th>Targeted</th><th>Avg ARPU</th><th>Cost (12m)</th><th>Saved Margin</th><th>Net Profit</th><th>ROI</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>P1: Rule-Based Mass</strong> <span class="pill pill-red">No ML</span></td>
        <td>Generic $35 credit to all <code>eqpdays&ge;365</code> or <code>change_mou&lt;-50</code></td>
        <td>{p1['n_targeted']:,}</td>
        <td>${p1['avg_arpu_targeted']:.0f}</td>
        <td>${p1['total_cost']/1e6:.2f}M</td>
        <td>${p1['saved_margin']/1e6:.2f}M</td>
        <td style="color:#dc2626;"><strong>${p1['net_profit']/1e6:.2f}M</strong></td>
        <td style="color:#dc2626;"><strong>{p1['roi_pct']:.0f}%</strong></td>
      </tr>
      <tr>
        <td><strong>P2: ML Risk-Only</strong> <span class="pill pill-blue">Risk Only</span></td>
        <td>Generic $50 offer to Top 20% highest <code>P(churn)</code></td>
        <td>{p2['n_targeted']:,}</td>
        <td>${p2['avg_arpu_targeted']:.0f}</td>
        <td>${p2['total_cost']/1e6:.2f}M</td>
        <td>${p2['saved_margin']/1e6:.2f}M</td>
        <td>${p2['net_profit']/1e6:.2f}M</td>
        <td>{p2['roi_pct']:.0f}%</td>
      </tr>
      <tr class="win">
        <td><strong>P3: Value-Weighted ML</strong> <span class="pill pill-green">SELECTED</span></td>
        <td>Top 15% by <code>P(churn) &times; CLV_12m</code> + SHAP playbooks</td>
        <td><strong>{p3['n_targeted']:,}</strong></td>
        <td><strong>${p3['avg_arpu_targeted']:.0f}</strong></td>
        <td><strong>${p3['total_cost']/1e6:.2f}M</strong></td>
        <td><strong>${p3['saved_margin']/1e6:.2f}M</strong></td>
        <td style="color:#059669;"><strong>${p3['net_profit']/1e6:.2f}M</strong></td>
        <td style="color:#059669;"><strong>{p3['roi_pct']:.0f}%</strong></td>
      </tr>
    </tbody>
  </table>
  <img src="{img('08_proposals_profit_roi.png')}" class="chart" style="height:60mm;" />
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>11 / 15</span></div>
</div>

<!-- SLIDE 12: RECOMMENDED SOLUTION ARCHITECTURE & PLAYBOOKS -->
<div class="slide">
  <div class="kicker">11 · Recommended Solution Design</div>
  <div class="slide-title">Operationalizing Proposal 3: Monthly ML Scoring &rarr; 4 SHAP-Triggered Retention Playbooks</div>
  <div class="card-accent" style="margin-bottom:3.5mm;">
    <p><strong>End-to-End Monthly Workflow:</strong> (1) Feature store refreshes 116 features &rarr; (2) Ensemble scores <code>P(churn)</code> &amp; ranks by <code>Expected Loss = P(churn) &times; ARPU &times; 12 &times; 60%</code> &rarr; (3) Top 15% (15,000 accounts, avg ARPU ${p3['avg_arpu_targeted']:.0f}) routed via SHAP triggers to CRM &rarr; (4) Automated outreach + 90-day tracking.</p>
  </div>
  <table style="margin-bottom:3.5mm;">
    <thead>
      <tr><th>SHAP-Triggered Playbook</th><th>Trigger Rule (within Top 15%)</th><th>Volume</th><th>Avg ARPU</th><th>Offer Design &amp; Expected Cost</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>1. Plan Right-Sizing</strong></td>
        <td><code>ovrrev_Mean &ge; $20/mo</code> (Bill Shock)</td>
        <td>{roi['playbook_breakdown'].get('Plan Right-Sizing (Bill Shock)', {}).get('customers', 0):,}</td>
        <td>${roi['playbook_breakdown'].get('Plan Right-Sizing (Bill Shock)', {}).get('avg_arpu', 0):.0f}</td>
        <td>Proactive migration to right-sized bundle + 1-month overage waiver ($30/user)</td>
      </tr>
      <tr>
        <td><strong>2. Handset Upgrade + Lock-in</strong></td>
        <td><code>eqpdays &ge; 365d</code> (Aging Handset)</td>
        <td>{roi['playbook_breakdown'].get('Handset Upgrade + 12m Lock-in', {}).get('customers', 0):,}</td>
        <td>${roi['playbook_breakdown'].get('Handset Upgrade + 12m Lock-in', {}).get('avg_arpu', 0):.0f}</td>
        <td>Subsidized trade-in / new handset + 12-month loyalty agreement ($65/user)</td>
      </tr>
      <tr>
        <td><strong>3. Silent-Churn VIP Check-in</strong></td>
        <td><code>change_mou &lt; -50</code> &amp; low support contact</td>
        <td>{roi['playbook_breakdown'].get('Proactive Silent-Churn Check-in', {}).get('customers', 0):,}</td>
        <td>${roi['playbook_breakdown'].get('Proactive Silent-Churn Check-in', {}).get('avg_arpu', 0):.0f}</td>
        <td>Proactive concierge call + bonus minutes/data credit ($30/user)</td>
      </tr>
      <tr>
        <td><strong>4. Loyalty Credit + ASL Guard</strong></td>
        <td>Other High-Value At-Risk</td>
        <td>{roi['playbook_breakdown'].get('Loyalty Credit + ASL Protection', {}).get('customers', 0):,}</td>
        <td>${roi['playbook_breakdown'].get('Loyalty Credit + ASL Protection', {}).get('avg_arpu', 0):.0f}</td>
        <td>$35 loyalty credit + opt-in Account Spending Limit alerts ($35/user)</td>
      </tr>
    </tbody>
  </table>
  <div class="card">
    <p><strong>Stakeholder Alignment:</strong> <em>Data Science</em> owns monthly scoring &amp; drift checks · <em>CRM/Marketing</em> executes multi-channel outreach (SMS/App/Email/Outbound VIP) · <em>Finance</em> audits incremental margin against the holdout control group.</p>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>12 / 15</span></div>
</div>

<!-- SLIDE 13: FINANCIAL VERIFICATION & SENSITIVITY ANALYSIS -->
<div class="slide">
  <div class="kicker">12 · Quantitative Verification &amp; Stress Testing</div>
  <div class="slide-title">Proposal 3 Stays Profitable (${s_cons['net_profit']/1e6:.2f}M, {s_cons['roi_pct']:.0f}% ROI) Even Under Half Expected Lift</div>
  <img src="{img('09_targeting_curve_and_sensitivity.png')}" class="chart" style="height:68mm; margin-bottom:3.5mm;" />
  <div class="card">
    <h3>Transparent Financial Assumptions &amp; Stress Test (Holdout N=20,000 Scaled &times;5 to 100,000 Base)</h3>
    <ul>
      <li><strong>Conservative Accounting:</strong> 60% wireless service contribution margin over a 12-month horizon; only <em>actual churners</em> (<code>churn=1</code>) generate incremental saved margin while false positives incur pure offer cost.</li>
      <li><strong>Sensitivity Results (Top 15% = 15,000 targeted, Cost = ${p3['total_cost']/1e6:.2f}M):</strong> Conservative (~10% save rate) = <strong>${s_cons['net_profit']/1e6:.2f}M ({s_cons['roi_pct']:.0f}% ROI)</strong> · Base (~20%) = <strong>${s_base['net_profit']/1e6:.2f}M ({s_base['roi_pct']:.0f}% ROI)</strong> · Optimistic (~30%) = <strong>${s_opt['net_profit']/1e6:.2f}M ({s_opt['roi_pct']:.0f}% ROI)</strong>.</li>
    </ul>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>13 / 15</span></div>
</div>

<!-- SLIDE 14: LIMITATIONS & CONTINUOUS VERIFICATION CYCLE -->
<div class="slide">
  <div class="kicker">13 · Limitations, Risks &amp; Continuous Verification</div>
  <div class="slide-title">Addressing PoC Limitations Through a 90-Day Randomized A/B Pilot and MLOps Monitoring</div>
  <div class="row" style="height:98mm;">
    <div class="col card-red">
      <h3>Key Limitations of This PoC</h3>
      <ul>
        <li><strong>Correlation vs. Causation:</strong> Historical data proves <code>eqpdays</code> and <code>change_mou</code> predict churn, but true offer redemption lift must be measured experimentally.</li>
        <li><strong>Balanced PoC Sampling:</strong> The ~49.6% churn rate reflects a balanced dataset; in live production (typically 1.5–2.5% monthly churn), probabilities must be recalibrated (Platt/Isotonic scaling) to preserve ROI thresholds.</li>
        <li><strong>Missing Competitor &amp; Price Data:</strong> External competitor promotions and NPS sentiment are absent and should be integrated in Phase 2.</li>
        <li><strong>"Sleeping Dog" Risk:</strong> Contacting undecided users can occasionally trigger cancellation; uplift modeling mitigates this over time.</li>
      </ul>
    </div>
    <div class="col card-green">
      <h3>Continuous Verification &amp; Feedback Loop</h3>
      <ul>
        <li><strong>Controlled A/B Test (Days 1–90):</strong> Randomly split the Top 15% high-value risk cohort into <strong>80% Treatment</strong> (receives SHAP playbook) vs. <strong>20% Holdout Control</strong> (no offer).</li>
        <li><strong>Primary KPIs:</strong> Incremental 90-day retention uplift (&Delta; churn), Net Incremental Margin per targeted user, and offer redemption rate by playbook.</li>
        <li><strong>Model Governance &amp; Drift:</strong> Monthly PSI (Population Stability Index) and AUC tracking; automated quarterly retraining using newly observed A/B outcomes.</li>
        <li><strong>Evolution to Uplift Modeling:</strong> After 90 days of A/B data, upgrade from churn prediction to <em>Causal Uplift Modeling (T-Learner)</em> to target only "Persuadables".</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC</span><span>14 / 15</span></div>
</div>

<!-- SLIDE 15: ROADMAP & REFERENCES -->
<div class="slide">
  <div class="kicker">14 · Implementation Roadmap &amp; References</div>
  <div class="slide-title">Phased 6-Month Rollout Minimizes Execution Risk Before Full Production Scale</div>
  <div class="row">
    <div class="col card">
      <h3>Month 1: Calibration &amp; CRM</h3>
      <ul>
        <li>Recalibrate ensemble on live production base rate.</li>
        <li>Connect monthly scoring + SHAP reason codes to CRM.</li>
        <li>Finalize legal/pricing terms for the 4 playbooks.</li>
      </ul>
    </div>
    <div class="col card-accent">
      <h3>Months 2–4: Controlled A/B Pilot</h3>
      <ul>
        <li>Launch 80/20 randomized pilot on Top 15% value-at-risk cohort (15,000 accounts).</li>
        <li>Track weekly redemption, save rate, and customer feedback.</li>
        <li>Gate criterion: Net ROI &ge; 100% vs. holdout control.</li>
      </ul>
    </div>
    <div class="col card-green">
      <h3>Months 5–6: Scale &amp; Uplift V2</h3>
      <ul>
        <li>Roll out winning playbooks across all regions.</li>
        <li>Train Causal Uplift model using pilot treatment/control data.</li>
        <li>Add NPS surveys &amp; competitor price signals to feature store.</li>
      </ul>
    </div>
  </div>
  <div class="card" style="margin-top:2mm;">
    <h3>Key References</h3>
    <ul style="font-size:8pt;">
      <li><strong>Matsuo-Iwasawa Lab, University of Tokyo (2026):</strong> GCI World Lecture Materials (Sessions 1–12) &amp; Final Assignment Tutorial.</li>
      <li><strong>Teradata Center for CRM / Duke University:</strong> Telecom Churn Dataset (Cell2Cell benchmark framework for customer retention modeling).</li>
      <li><strong>Reichheld, F. (Bain &amp; Company / HBR):</strong> Prescription for Cutting Costs — Economics of Customer Retention vs. Acquisition.</li>
      <li><strong>Lundberg, S. M. &amp; Lee, S.-I. (NeurIPS 2017):</strong> A Unified Approach to Interpreting Model Predictions (SHAP / TreeSHAP).</li>
      <li><strong>Ke, G. et al. (NeurIPS 2017) &amp; Prokhorenkova, L. et al. (NeurIPS 2018):</strong> LightGBM &amp; CatBoost Gradient Boosted Decision Trees.</li>
    </ul>
  </div>
  <div class="footer"><span>GCI World Final Assignment · Company A Telecom PoC · edujmr17</span><span>15 / 15</span></div>
</div>

</body>
</html>
"""

html_path = OUT_DIR / "slides.html"
pdf_path = BASE / "edujmr17.pdf"
html_path.write_text(html, encoding="utf-8")
HTML(str(html_path)).write_pdf(str(pdf_path))

from pypdf import PdfReader
reader = PdfReader(str(pdf_path))
print(f"Generated {pdf_path} with {len(reader.pages)} pages!")
assert len(reader.pages) <= 15, f"Exceeded 15 pages: {len(reader.pages)}"
