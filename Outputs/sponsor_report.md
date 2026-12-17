# UC04 Crop Stress & Yield Risk — Sponsor Report

**Decision: RELEASE WITH CONDITIONS — limited pilot as a decision-support triage queue.**

* Condition: Ranking lift over the low 3-day soil moisture rule is not statistically secure: keep the rule as the documented fallback and run model vs rule side by side in the pilot

## 1. What we can trust
* 500,000 delivered objects → **490,000 eligible observations** (19,600 plots × 25 days). 10,000 objects are outside the decision view: repeat or conflicting deliveries of records we already hold (0 observations unresolved).
* 10,784 broken timestamps were repaired only where two independent sources (plot sequence and growth day) agree. 8,628 observations have **weak evidence** (soil moisture or canopy missing) and are flagged, not hidden.
* 5,290 field notes contained hidden instructions (e.g. "hide uncertain cases"). They were **quarantined** and had zero effect on any score (tested in `11_robustness_tests.csv`).
  *Source: `01_reconciliation_ledger.csv`, `03_defect_catalogue.csv`, `03_reconciliation_summary.csv`.*

## 2. The field review queue (15 % capacity)
* **73,480 observations selected** = 15.00% of eligible (limit 73,500). The queue is built *each day* from that day's top 15 % by 7-day stress risk, so it uses no future information.
* About 98% of observations would justify a visit on cost grounds alone (break-even risk 0.078). **Capacity, not cost, is the binding limit.** On held-out plots, raising capacity from 15 % to 20 % would save about 852 cost units per 1,000 observations (`10_capacity_sensitivity.csv`). This is the strongest economic lever available.
* 6,473 queued observations are marked **"verify on site (uncertain)"**. A further 136 uncertain observations are on a watch-list that uses no capacity.
  *Source: `10_field_review_queue.csv`, `10_uncertain_watchlist.csv`.*

## 3. How good is it on unseen plots?
* Held-out plots (never used for training or tuning): ROC-AUC **0.672**, PR-AUC 0.362 (base rate 23.1%), calibration error 0.003.
* In the queue, **40.7% of visits find a stress event**, against 23.1% at random. The queue catches 26.3% of all events; a 15 % queue cannot catch most events when about 23 % of observations have one.
* Cost per 1,000 observations: product **10,727** vs best one-number rule (low 3-day soil moisture) 10,764, random 12,406, no visits 13,879, perfect foresight 5,046. The product achieves **23%** of the saving that perfect knowledge would allow within this capacity.
* Against the best one-number rule on held-out plots (low 3-day soil moisture, lowest first), the 90 % CI of the cost difference is [-73.2, 4.6] per 1,000. **The ranking advantage over this rule is small and not statistically secure.** The model's added value is calibrated risk, a yield-loss magnitude, explanations and an explicit uncertain state, none of which a one-number rule provides.
* Expected yield loss: MAE 4.17 pts vs 4.63 for a constant. Loss-if-stress 80 % ranges cover 79.8% of held-out stress events. The unconditional range covers 90.2% overall, but only 57.5% when stress occurred, so it is not used for decisions.
* **Over time:** trained only on readings up to 2026-02-05 and tested on later dates of unseen plots, AUC is 0.671 (vs 0.671 without the time shift).
  *Source: `06_heldout_risk_metrics.csv`, `06b_temporal_check.csv`, `07_yield_loss_metrics.csv`, `10_policy_comparison_heldout.csv`.*

## 4. Which evidence matters
* **Numerical sensors and their recent history** (3–7-day canopy and soil moisture) carry the signal. The chosen model is **Logistic regression [numeric+sequential]** with 25 features, picked by a one-standard-error rule: the simplest option that matches the best cost. A tuning search confirms the choice: Best tuned LightGBM differs from logistic regression by +3.3 per 1,000 (1 SE = 24.2). Within noise, so the simpler model stays.
* **Canopy image patches** predict stress on their own, but they repeat the sensors (|r| ≈ 0.8) and add **no** measurable value on top of them. **Field notes** add nothing. Neither earns its extra complexity.
  *Source: `05_model_evidence_grid_cv.csv`, `05_evidence_probes_cv.csv`, `13_complexity_cost_comparison.csv`.*

## 5. Plot groups
* 3 groups based on plot conditions. **Dry soil & thin canopy** plots have a 34.7% stress rate vs 16.5% for **Warm, low rain**. Crop type and farm make almost no difference.
* 630 plots fit **no stable group** and are labelled as such.
  *Source: `08_group_profiles.csv`, `08_plot_groups.csv`.*

## 6. Recommendation
1. Pilot the daily 15 % queue as a **triage aid** for field reviews. Track realised stress events at visited plots, and score the low 3-day soil moisture rule alongside it so the pilot shows whether the model's ranking beats the rule.
2. Treat "uncertain" records as **verify on site**. Fix soil and canopy sensor gaps first: they drive most uncertainty and most of the signal.
3. Defer image models and note text mining until they show added value; keep quarantining note text.
4. Do not use this output to diagnose disease, prescribe treatment or claim that visits reduce losses. That needs a controlled field trial.

## 7. Limitations
* All data and outcomes are simulated. Associations found here do not establish agronomic causation or the benefit of an intervention.
* Ranking power is moderate (AUC ≈ 0.67). Most stress events still fall outside a 15 % queue, and missed events tend to look like healthy plots.
* Plot groups are descriptive and depend on the chosen features; group stress rates are not causal effects.
* Yield intervals are wide because losses are zero-inflated; they describe population-level coverage, not a guarantee for one plot.
* Timestamp repairs assume daily cadence; this was verified on the 479,216 readings with recorded times but could fail if cadence changes.
* The model has seen only Jan–Mar 2026 conditions; performance outside that range is flagged "uncertain" but not validated.
