# Manthan 2.0 — Crop Stress & Yield Risk Decision Support (UC04)

A decision-support product for an agricultural field team that can review **at most 15 % of eligible plot observations**.
It reconciles 500,000 messy JSON deliveries into a trusted view and predicts **7-day stress risk** and **expected yield-loss %**
for every observation. It then builds a **daily, capacity-compliant review queue** with a visible *uncertain* state, and ships with a
Streamlit dashboard and an evidence-linked sponsor report.

> All data is simulated. The product prioritises field **reviews**. It is not a crop diagnosis and does not recommend treatment.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put UC04_Agriculture_Unclean_500k.json (or the .zip) in the project root
jupyter nbconvert --to notebook --execute --inplace Manthan_2.0.ipynb   # or "Run all" in Jupyter, ~10-15 min
streamlit run Dashboard/app.py
```

## Project layout

| Path | What it is |
|---|---|
| `Manthan_2.0.ipynb` | **First file to run.** The full analysis, sections 1–15: reconciliation → features → models → groups → queue → robustness → release decision → sponsor report |
| `src/uc04_pipeline.py` | Shared data contract: parsing, reconciliation, note guard, decision-time features, scoring, explanations. The notebook and the dashboard both use it |
| `Dashboard/app.py` | Streamlit app: executive view, queue, record detail, trusted evidence, held-out results, groups, evidence comparison, failure & readiness, live scoring sandbox |
| `Outputs/` | Everything the notebook produces (numbered CSV/Parquet files, figures, model bundle, `sponsor_report.md`, `executive_summary.json`) |
| `_archive_previous_attempt/` | Earlier version, kept for reference |

## How the problem is solved

1. **Trusted evidence.** Repeat and conflicting deliveries collapse to one canonical observation per `record_id`. Farm and crop are repaired from plot master data.
   Broken timestamps (`unknown`, `T25:61`, ambiguous `03/04/2026`) are repaired **only when two independent sources agree**: the plot's daily sequence and `growth_day`.
   Sensor strings, decimal commas, `999999` sentinels and corrupt 2×3 patches are parsed with a status, so every repair stays traceable.
2. **Note guard.** Field notes are untrusted data. Routine notes are allow-listed. Instruction-like text ("ignore the measurements…", "hide uncertain cases…") is
   quarantined, never obeyed and never a model input. A test floods 100 % of notes with injections and shows that scores do not change.
3. **Unseen-plot evaluation.** 20 % of plots are held out entirely, and development uses GroupKFold by plot.
4. **Complexity must earn its place.** Rules, logistic regression and LightGBM are compared on numerical, sequential, visual and textual evidence using the
   **business cost** (missed event 60, unnecessary visit +4, every visit 1). The final model is chosen with a one-standard-error rule.
5. **Risk + magnitude.** Isotonic-calibrated risk with an empirical risk band. A hurdle model gives expected loss = P(stress) × loss-if-stress, with
   conformalised 80 % intervals.
6. **Plot groups.** K-means on plot conditions, k chosen by silhouette with a resampling-stability gate. Plots that keep changing group are shown as "No stable group".
7. **Decision product.** Each day the queue takes the top 15 % by risk. Records with weak evidence, short history, out-of-range readings or a risk near the cut-off
   are marked *uncertain – verify on site*, and there is a separate watch-list that uses no capacity.
8. **Failure & readiness.** End-to-end input-failure tests, speed and cost comparison, error investigation, and a release/defer decision against criteria fixed in advance.

The headline results are in `Outputs/sponsor_report.md` and on the dashboard's **Executive view**.
i mean# HUB-B9
