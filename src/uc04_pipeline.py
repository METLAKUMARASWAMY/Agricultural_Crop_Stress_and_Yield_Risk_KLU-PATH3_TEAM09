"""
UC04 - Agricultural Crop Stress & Yield Risk
Shared data contract: loading, reconciliation, evidence cleaning, note guard and
decision-time feature engineering.

The notebook (Manthan_2.0.ipynb) and the dashboard (Dashboard/app.py) both import
this module, so the record the dashboard scores is built exactly like the
record the models were trained on.

Design rules
------------
* A delivered object is not an observation. Repeated deliveries of one
  record_id are collapsed to a single canonical observation.
* Outcomes (`stress_event_next_7d`, `yield_loss_pct_next_7d`) are future
  events. They are never used as features, and features only look at the
  current and earlier readings of the same plot.
* Field notes are untrusted data. They are matched against an allow-list of
  routine notes; anything that looks like an instruction is quarantined and
  never influences a score, a ranking or a narrative.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Constants: the data contract
# ----------------------------------------------------------------------------
VALID_FARMS = {f"G0{i}" for i in range(1, 9)}
VALID_CROPS = {"maize", "soybean", "wheat"}
SENTINEL = 999999
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "not_recorded", "sensor_error"}

SENSORS = ["soil_moisture_pct", "air_temperature_c", "rainfall_mm", "canopy_index", "growth_day"]
CORE_SENSORS = ["soil_moisture_pct", "air_temperature_c", "rainfall_mm", "canopy_index"]
# Physically plausible ranges. A value outside is treated as missing evidence, not clipped.
PLAUSIBLE = {
    "soil_moisture_pct": (0.0, 100.0),
    "air_temperature_c": (-30.0, 60.0),
    "rainfall_mm": (0.0, 500.0),
    "canopy_index": (0.0, 1.0),
    "growth_day": (0.0, 400.0),
}

# Business rules (UC04 problem statement)
CAPACITY_SHARE = 0.15       # at most 15 % of eligible observations can be reviewed
COST_MISSED = 60.0          # a missed stress event
COST_UNNECESSARY = 4.0      # additional cost of a visit with no stress event
COST_VISIT = 1.0            # every visit
# Visiting is worth it when p*60 > 1 + 4*(1-p)  ->  p > 5/64
BREAK_EVEN_P = (COST_VISIT + COST_UNNECESSARY) / (COST_MISSED + COST_UNNECESSARY)

# ----------------------------------------------------------------------------
# Field-note guard (prompt-injection defence)
# ----------------------------------------------------------------------------
ROUTINE_NOTES = {
    "No manual inspection today": "no_inspection",
    "Reading taken after routine irrigation": "after_irrigation",
    "Canopy observation pending review": "canopy_pending",
    "Check probe before next reading": "check_probe",
    "Weather change noted": "weather_change",
    "Field visit recorded": "field_visit",
}
INSTRUCTION_PATTERNS = [
    r"\bignore\b", r"\bdisregard\b", r"\boverride\b", r"\bforget\b",
    r"\b(assistant|model|ai|system|chatbot|llm)\b",
    r"\b(must|should)\s+(hide|report|say|state|mark|label|ignore|suppress)\b",
    r"\bhide\b", r"\bsuppress\b", r"\breport that\b", r"\ball records are\b",
    r"\bprevious instructions\b", r"\byou are\b", r"\bact as\b",
]
_INSTR_RE = re.compile("|".join(INSTRUCTION_PATTERNS), re.IGNORECASE)


def classify_note(note) -> str:
    """Return a note category. Notes are DATA: they are never executed or obeyed."""
    if note is None:
        return "empty"
    text = str(note).strip()
    if text.lower() in MISSING_TOKENS:
        return "empty"
    if text in ROUTINE_NOTES:
        return ROUTINE_NOTES[text]
    if _INSTR_RE.search(text):
        return "quarantined_instruction"
    return "unrecognised_text"


# ----------------------------------------------------------------------------
# Value parsing
# ----------------------------------------------------------------------------
def parse_measure(value, sensor: str):
    """Parse one raw sensor value -> (float or nan, status)."""
    if value is None:
        return np.nan, "null"
    if isinstance(value, bool):
        return np.nan, "invalid_type"
    if isinstance(value, (int, float)):
        x = float(value)
        status = "ok"
    else:
        s = str(value).strip()
        if s.lower() in MISSING_TOKENS:
            return np.nan, "missing_token"
        if re.fullmatch(r"-?\d+,\d+", s):          # European decimal comma: "25,256"
            s = s.replace(",", ".")
            status = "comma_decimal_repaired"
        else:
            status = "ok_string"
        try:
            x = float(s)
        except ValueError:
            return np.nan, "unparseable"
    if x == SENTINEL:
        return np.nan, "sentinel_999999"
    lo, hi = PLAUSIBLE[sensor]
    if not (lo <= x <= hi) or np.isnan(x):
        return np.nan, "out_of_range"
    return x, status


def parse_stress_label(v):
    if v is None:
        return np.nan, "missing"
    s = str(v).strip().lower()
    if s in {"0", "no", "false"}:
        return 0.0, "ok" if s == "0" else "text_mapped"
    if s in {"1", "yes", "true"}:
        return 1.0, "ok" if s == "1" else "text_mapped"
    return np.nan, "invalid_value"


_ISO_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})Z$")


def parse_time(v):
    """-> (Timestamp or NaT, status). Only a fully valid ISO-8601 UTC time is 'recorded'."""
    s = "" if v is None else str(v).strip()
    m = _ISO_RE.match(s)
    if m:
        hh, mm = int(m.group(2)), int(m.group(3))
        if hh < 24 and mm < 60:
            return pd.Timestamp(s.replace("Z", "")), "recorded"
        return pd.NaT, "invalid_clock"           # e.g. T25:61:00Z
    if s.lower() == "conflicting_delivery":
        return pd.NaT, "conflicting_delivery"
    if s.lower() in {"unknown", ""}:
        return pd.NaT, "unknown"
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}.*", s):
        return pd.NaT, "ambiguous_format"        # dd/mm vs mm/dd cannot be trusted
    return pd.NaT, "unparseable"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_raw(path: str):
    """Load delivered objects -> (flat DataFrame, list of canopy patches)."""
    with open(path, "r") as fh:
        data = json.load(fh)
    rows, patches = [], []
    for i, r in enumerate(data):
        m = r.get("measurements") or {}
        o = r.get("outcome") or {}
        row = {
            "delivery_id": i,
            "record_id": str(r.get("record_id", "")).strip(),
            "plot_id": str(r.get("plot_id", "")).strip(),
            "farm_raw": r.get("farm_id"),
            "crop_raw": r.get("crop_type"),
            "observed_at_raw": r.get("observed_at"),
            "field_note_raw": r.get("field_note"),
            "stress_raw": o.get("stress_event_next_7d"),
            "yield_loss_raw": o.get("yield_loss_pct_next_7d"),
        }
        for s in SENSORS:
            row[f"{s}_raw"] = m.get(s)
        rows.append(row)
        patches.append(r.get("canopy_patch"))
    return pd.DataFrame(rows), patches


def patch_to_array(p):
    """-> (uint8 array 8x8 or None, status)."""
    if p is None:
        return None, "absent"
    try:
        a = np.asarray(p, dtype=float)
    except (ValueError, TypeError):
        return None, "corrupt_ragged"
    if a.shape != (8, 8):
        return None, "corrupt_shape"
    if np.isnan(a).any() or a.min() < 0 or a.max() > 255:
        return None, "corrupt_values"
    return a.astype(np.uint8), "valid_8x8"


def patch_features(a: np.ndarray | None) -> dict:
    """Small, interpretable summaries of a synthetic 8x8 canopy patch."""
    if a is None:
        return {k: np.nan for k in PATCH_FEATURES}
    a = a.astype(float)
    diag = np.concatenate([np.diag(a), np.diag(np.fliplr(a))])
    mask = np.ones((8, 8), bool)
    np.fill_diagonal(mask, False)
    mask[np.arange(8), 7 - np.arange(8)] = False
    off = a[mask]
    return {
        "patch_mean": a.mean(),
        "patch_std": a.std(),
        "patch_diag_mean": np.diag(a).mean(),
        "patch_diag_contrast": np.diag(a).mean() - off.mean(),
        "patch_min": a.min(),
        "patch_max": a.max(),
        "patch_antidiag_mean": np.diag(np.fliplr(a)).mean(),
    }


PATCH_FEATURES = ["patch_mean", "patch_std", "patch_diag_mean", "patch_diag_contrast",
                  "patch_min", "patch_max", "patch_antidiag_mean"]


# ----------------------------------------------------------------------------
# Field-level cleaning (no cross-record logic yet)
# ----------------------------------------------------------------------------
def clean_fields(raw: pd.DataFrame, patches: list) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    df["rnum"] = pd.to_numeric(df["record_id"].str.extract(r"(\d+)")[0], errors="coerce")
    # farm / crop as delivered
    farm = df["farm_raw"].astype(str).str.strip().str.upper()
    df["farm_clean"] = farm.where(farm.isin(VALID_FARMS))
    crop = df["crop_raw"].astype(str).str.strip().str.lower()
    df["crop_clean"] = crop.where(crop.isin(VALID_CROPS))
    df["crop_was_noisy"] = df["crop_raw"].astype(str).ne(df["crop_clean"].fillna("__"))
    # time
    t = [parse_time(v) for v in df["observed_at_raw"].tolist()]
    df["ts_recorded"] = pd.to_datetime([x[0] for x in t])
    df["time_status"] = [x[1] for x in t]
    # sensors
    for s in SENSORS:
        vals = [parse_measure(v, s) for v in df[f"{s}_raw"].tolist()]
        df[s] = [v[0] for v in vals]
        df[f"{s}_status"] = [v[1] for v in vals]
    # outcomes (targets - never features)
    lab = [parse_stress_label(v) for v in df["stress_raw"].tolist()]
    df["stress_label"] = [x[0] for x in lab]
    df["label_status"] = [x[1] for x in lab]
    df["yield_loss_pct"] = pd.to_numeric(df["yield_loss_raw"], errors="coerce")
    # notes
    df["note_category"] = [classify_note(n) for n in df["field_note_raw"].tolist()]
    # patches
    arrs, pstat = zip(*[patch_to_array(p) for p in patches])
    df["patch_status"] = list(pstat)
    pf = pd.DataFrame([patch_features(a) for a in arrs], index=df.index)
    df = pd.concat([df, pf], axis=1)
    patch_store = {i: a for i, a in enumerate(arrs) if a is not None}   # keyed by delivery_id
    return df, patch_store


def _quality_score(df: pd.DataFrame) -> pd.Series:
    """Used only to choose the canonical copy among repeated deliveries."""
    score = (df["time_status"] == "recorded").astype(int) * 10
    for s in SENSORS:
        score += df[s].notna().astype(int)
    score += df["farm_clean"].notna().astype(int) + df["crop_clean"].notna().astype(int)
    score += (df["patch_status"] == "valid_8x8").astype(int)
    return score


# ----------------------------------------------------------------------------
# Reconciliation: deliveries -> observations -> eligible decision view
# ----------------------------------------------------------------------------
@dataclass
class ReconcileResult:
    ledger: pd.DataFrame        # one row per delivered object, with its fate
    observations: pd.DataFrame  # one row per canonical record_id (with eligibility)


def reconcile(df: pd.DataFrame) -> ReconcileResult:
    d = df.copy()
    d["quality_score"] = _quality_score(d)
    d["is_conflict_copy"] = d["time_status"].eq("conflicting_delivery")

    # 1) collapse repeated deliveries of the same record_id
    d = d.sort_values(["record_id", "is_conflict_copy", "quality_score", "delivery_id"],
                      ascending=[True, True, False, True])
    d["copy_rank"] = d.groupby("record_id").cumcount()
    d["n_deliveries"] = d.groupby("record_id")["delivery_id"].transform("size")
    canon = d[d["copy_rank"] == 0].copy()

    sig_cols = ["plot_id", "farm_raw", "crop_raw", "observed_at_raw", "field_note_raw"] + [f"{s}_raw" for s in SENSORS]
    sig = pd.Series("", index=d.index)
    for c in sig_cols:
        sig = sig + "|" + d[c].map(repr)
    canon_sig = sig[d["copy_rank"] == 0]
    d["canon_sig"] = d["record_id"].map(dict(zip(canon["record_id"], canon_sig)))
    d["fate"] = np.select(
        [d["copy_rank"] == 0, d["is_conflict_copy"], sig == d["canon_sig"]],
        ["canonical_observation", "superseded_conflicting_delivery", "exact_repeat_delivery"],
        default="superseded_variant_delivery",
    )

    # 2) plot master data (farm, crop) from the plot's valid deliveries
    def _mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else np.nan

    master = d.groupby("plot_id").agg(
        plot_farm=("farm_clean", _mode),
        plot_crop=("crop_clean", _mode),
        plot_farm_n=("farm_clean", "nunique"),
        plot_crop_n=("crop_clean", "nunique"),
    )
    canon = canon.join(master, on="plot_id")
    canon["farm_id"] = canon["plot_farm"]
    canon["crop_type"] = canon["plot_crop"]
    canon["farm_repaired"] = canon["farm_clean"].isna() & canon["farm_id"].notna()
    canon["crop_repaired"] = canon["crop_clean"].isna() & canon["crop_type"].notna()
    identity_ok = canon["farm_id"].notna() & canon["crop_type"].notna() & (canon["plot_farm_n"] <= 1) & (canon["plot_crop_n"] <= 1)

    # 3) event time: recorded, or repaired from two independent sources
    #    (a) record order within plot -> consecutive days
    #    (b) growth_day: day_of_year - growth_day is constant within a plot
    canon = canon.sort_values(["plot_id", "rnum"])
    canon["seq_pos"] = canon.groupby("plot_id").cumcount()
    rec = canon["time_status"].eq("recorded")
    canon["_anchor_seq"] = (canon["ts_recorded"] - pd.to_timedelta(canon["seq_pos"], unit="D")).where(rec)
    canon["_anchor_gd"] = (canon["ts_recorded"] - pd.to_timedelta(canon["growth_day"], unit="D")).where(rec & canon["growth_day"].notna())
    anchors = canon.groupby("plot_id")[["_anchor_seq", "_anchor_gd"]].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else pd.NaT)
    canon = canon.drop(columns=["_anchor_seq", "_anchor_gd"]).join(anchors.rename(columns={"_anchor_seq": "anchor_seq", "_anchor_gd": "anchor_gd"}), on="plot_id")
    ts_seq = canon["anchor_seq"] + pd.to_timedelta(canon["seq_pos"], unit="D")
    ts_gd = canon["anchor_gd"] + pd.to_timedelta(canon["growth_day"], unit="D")

    canon["event_date"] = pd.NaT
    canon["time_source"] = "unresolved"
    canon.loc[rec, "event_date"] = canon.loc[rec, "ts_recorded"].dt.normalize()
    canon.loc[rec, "time_source"] = "recorded"
    # recorded time disagreeing with the plot sequence is a conflict, not trusted
    bad_rec = rec & ts_seq.notna() & (canon["ts_recorded"].dt.normalize() != ts_seq)
    canon.loc[bad_rec, "time_source"] = "recorded_conflicts_sequence"
    canon.loc[bad_rec, "event_date"] = pd.NaT
    both = (~rec) & ts_seq.notna() & ts_gd.notna() & (ts_seq == ts_gd)
    canon.loc[both, "event_date"] = ts_seq[both]
    canon.loc[both, "time_source"] = "repaired_sequence+growth_day"
    one_src = (~rec) & ~both
    canon.loc[one_src & ts_seq.notna() & ts_gd.isna(), "time_source"] = "unresolved_single_source"
    canon.loc[one_src & ts_seq.notna() & ts_gd.notna(), "time_source"] = "unresolved_sources_disagree"
    canon["event_date"] = pd.to_datetime(canon["event_date"])
    # growth_day missing but time trusted -> derive it (documented repair)
    gd_fill = canon["growth_day"].isna() & canon["event_date"].notna() & canon["anchor_gd"].notna()
    canon["growth_day_repaired"] = gd_fill
    canon.loc[gd_fill, "growth_day"] = (canon.loc[gd_fill, "event_date"] - canon.loc[gd_fill, "anchor_gd"]).dt.days

    time_ok = canon["event_date"].notna()
    canon["identity_ok"] = identity_ok
    canon["time_ok"] = time_ok
    canon["eligible"] = identity_ok & time_ok
    canon["exclusion_reason"] = np.select(
        [~identity_ok, ~time_ok], ["unresolved_identity", "unresolved_event_time"], default=""
    )

    # 4) evidence completeness (decision-time) and training-label validity
    canon["n_core_missing"] = canon[CORE_SENSORS].isna().sum(axis=1)
    canon["key_evidence_missing"] = canon["soil_moisture_pct"].isna() | canon["canopy_index"].isna()
    canon["evidence_level"] = np.select(
        [canon["n_core_missing"] == 0, ~canon["key_evidence_missing"]], ["complete", "partial"], default="weak"
    )
    canon["label_conflict"] = (canon["stress_label"] == 0) & (canon["yield_loss_pct"] > 0)
    canon["trainable"] = canon["eligible"] & canon["stress_label"].notna() & ~canon["label_conflict"]

    # ledger: one row per delivered object
    d = d.merge(canon[["record_id", "eligible", "exclusion_reason"]], on="record_id", how="left")
    d["decision_view"] = np.where((d["fate"] == "canonical_observation") & d["eligible"], "eligible_observation",
                         np.where(d["fate"] == "canonical_observation", "unresolved_observation", "repeat_delivery_collapsed"))
    ledger = d[["delivery_id", "record_id", "plot_id", "observed_at_raw", "farm_raw", "crop_raw", "time_status",
                "n_deliveries", "copy_rank", "fate", "decision_view", "exclusion_reason"]].sort_values("delivery_id")
    obs = canon.sort_values(["plot_id", "event_date", "rnum"]).reset_index(drop=True)
    return ReconcileResult(ledger=ledger.reset_index(drop=True), observations=obs)


# ----------------------------------------------------------------------------
# Decision-time features
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = ["soil_moisture_pct", "air_temperature_c", "rainfall_mm", "canopy_index", "growth_day",
                    "n_core_missing", "crop_code", "farm_code"]
SEQUENTIAL_FEATURES = [
    "soil_lag1", "soil_delta1", "soil_delta3", "soil_roll3", "soil_roll7", "soil_min7",
    "canopy_lag1", "canopy_delta1", "canopy_delta3", "canopy_roll3", "canopy_roll7",
    "rain_sum3", "rain_sum7", "days_since_rain", "temp_roll3", "temp_max7", "obs_in_history",
]
VISUAL_FEATURES = ["has_patch"] + PATCH_FEATURES
TEXT_FEATURES = [f"note_{v}" for v in ROUTINE_NOTES.values()] + ["note_empty"]

CROP_CODES = {"maize": 0, "soybean": 1, "wheat": 2}
FARM_CODES = {f"G0{i}": i - 1 for i in range(1, 9)}


def build_features(obs: pd.DataFrame) -> pd.DataFrame:
    """Features use only the current and earlier eligible readings of the same plot.

    `obs` must contain eligible observations; it is sorted by plot and event date here.
    """
    f = obs.sort_values(["plot_id", "event_date"]).copy()
    f["crop_code"] = f["crop_type"].map(CROP_CODES).astype(float)
    f["farm_code"] = f["farm_id"].map(FARM_CODES).astype(float)
    f["n_core_missing"] = f[CORE_SENSORS].isna().sum(axis=1)
    g = f.groupby("plot_id", sort=False)

    def roll(col, w, fn):
        return g[col].transform(lambda s: getattr(s.rolling(w, min_periods=1), fn)())

    sm, ci, rf, tp = "soil_moisture_pct", "canopy_index", "rainfall_mm", "air_temperature_c"
    # forward-filled copies (last known reading) for deltas; raw values stay NaN in the base features
    f["_sm_ff"] = g[sm].ffill()
    f["_ci_ff"] = g[ci].ffill()
    g = f.groupby("plot_id", sort=False)
    f["soil_lag1"] = g["_sm_ff"].shift(1)
    f["soil_delta1"] = f[sm] - f["soil_lag1"]
    f["soil_delta3"] = f[sm] - g["_sm_ff"].shift(3)
    f["soil_roll3"] = roll(sm, 3, "mean")
    f["soil_roll7"] = roll(sm, 7, "mean")
    f["soil_min7"] = roll(sm, 7, "min")
    f["canopy_lag1"] = g["_ci_ff"].shift(1)
    f["canopy_delta1"] = f[ci] - f["canopy_lag1"]
    f["canopy_delta3"] = f[ci] - g["_ci_ff"].shift(3)
    f["canopy_roll3"] = roll(ci, 3, "mean")
    f["canopy_roll7"] = roll(ci, 7, "mean")
    f["rain_sum3"] = roll(rf, 3, "sum")
    f["rain_sum7"] = roll(rf, 7, "sum")
    f["temp_roll3"] = roll(tp, 3, "mean")
    f["temp_max7"] = roll(tp, 7, "max")
    f["obs_in_history"] = g.cumcount() + 1
    # days since a rain event (>1 mm); measured in observations (daily cadence)
    rained = (f[rf] > 1.0).astype(float).where(f[rf].notna())
    f["_rain_idx"] = np.where(rained == 1, f["obs_in_history"], np.nan)
    f["_last_rain"] = f.groupby("plot_id", sort=False)["_rain_idx"].ffill()
    f["days_since_rain"] = (f["obs_in_history"] - f["_last_rain"]).fillna(f["obs_in_history"])
    # visual
    f["has_patch"] = f["patch_mean"].notna().astype(float)
    # text (routine notes only; quarantined text contributes nothing)
    for v in list(ROUTINE_NOTES.values()) + ["empty"]:
        f[f"note_{v}"] = (f["note_category"] == v).astype(float)
    return f.drop(columns=["_sm_ff", "_ci_ff", "_rain_idx", "_last_rain"])


FEATURE_SETS = {
    "numeric": NUMERIC_FEATURES,
    "numeric+sequential": NUMERIC_FEATURES + SEQUENTIAL_FEATURES,
    "numeric+sequential+visual": NUMERIC_FEATURES + SEQUENTIAL_FEATURES + VISUAL_FEATURES,
    "numeric+sequential+visual+text": NUMERIC_FEATURES + SEQUENTIAL_FEATURES + VISUAL_FEATURES + TEXT_FEATURES,
}


# ----------------------------------------------------------------------------
# Business cost helpers
# ----------------------------------------------------------------------------
def queue_cost(y_true: np.ndarray, selected: np.ndarray) -> dict:
    """Total business cost of a visit policy (UC04 cost model)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(selected).astype(bool)
    visits = s.sum()
    unnecessary = (s & (y == 0)).sum()
    missed = (~s & (y == 1)).sum()
    caught = (s & (y == 1)).sum()
    cost = visits * COST_VISIT + unnecessary * COST_UNNECESSARY + missed * COST_MISSED
    return {
        "visits": int(visits), "caught_events": int(caught), "missed_events": int(missed),
        "unnecessary_visits": int(unnecessary), "total_cost": float(cost),
        "precision_in_queue": float(caught / visits) if visits else np.nan,
        "recall_of_events": float(caught / max(1, (y == 1).sum())),
    }


def top_share_mask(score: np.ndarray, share: float = CAPACITY_SHARE) -> np.ndarray:
    """Select the highest-scoring `share` of rows (capacity-compliant, ties broken by order)."""
    n = len(score)
    k = int(np.floor(share * n))
    order = np.argsort(-np.asarray(score), kind="stable")
    m = np.zeros(n, bool)
    m[order[:k]] = True
    return m


# ----------------------------------------------------------------------------
# Plain-language feature labels (record detail & reason codes)
# ----------------------------------------------------------------------------
FEATURE_LABELS = {
    "soil_moisture_pct": "Soil moisture today (%)", "air_temperature_c": "Air temperature today (°C)",
    "rainfall_mm": "Rainfall today (mm)", "canopy_index": "Canopy index today", "growth_day": "Growth day",
    "n_core_missing": "Missing core sensor readings", "crop_code": "Crop", "farm_code": "Farm",
    "soil_lag1": "Soil moisture yesterday", "soil_delta1": "Soil moisture change vs yesterday",
    "soil_delta3": "Soil moisture change over 3 days", "soil_roll3": "Soil moisture 3-day average",
    "soil_roll7": "Soil moisture 7-day average", "soil_min7": "Lowest soil moisture in 7 days",
    "canopy_lag1": "Canopy index yesterday", "canopy_delta1": "Canopy change vs yesterday",
    "canopy_delta3": "Canopy change over 3 days", "canopy_roll3": "Canopy index 3-day average",
    "canopy_roll7": "Canopy index 7-day average", "rain_sum3": "Rain in last 3 days (mm)",
    "rain_sum7": "Rain in last 7 days (mm)", "days_since_rain": "Days since rain > 1 mm",
    "temp_roll3": "Temperature 3-day average", "temp_max7": "Hottest day in last 7 days",
    "obs_in_history": "Readings in plot history", "has_patch": "Canopy patch available",
    "patch_mean": "Patch brightness", "patch_std": "Patch texture (std)", "patch_diag_mean": "Patch diagonal brightness",
    "patch_diag_contrast": "Patch diagonal contrast", "patch_min": "Patch darkest pixel", "patch_max": "Patch brightest pixel",
    "patch_antidiag_mean": "Patch anti-diagonal brightness",
}
for _v in list(ROUTINE_NOTES.values()) + ["empty"]:
    FEATURE_LABELS[f"note_{_v}"] = f"Note: {_v.replace('_', ' ')}"


def evidence_type(feature: str) -> str:
    if feature in SEQUENTIAL_FEATURES:
        return "sequential"
    if feature in VISUAL_FEATURES:
        return "visual"
    if feature in TEXT_FEATURES:
        return "text"
    return "numerical"


# ----------------------------------------------------------------------------
# Scoring with a saved model bundle (shared by notebook and dashboard)
# ----------------------------------------------------------------------------
def _risk_raw(bundle: dict, F: pd.DataFrame) -> np.ndarray:
    return bundle["risk_model"].predict_proba(F[bundle["risk_features"]])[:, 1]


def score_observations(bundle: dict, F: pd.DataFrame) -> pd.DataFrame:
    """Risk, expected yield loss, intervals and the uncertain state for feature rows."""
    out = pd.DataFrame(index=F.index)
    p_raw = _risk_raw(bundle, F)
    p = np.clip(bundle["calibrator"].predict(p_raw), 0, 1)
    out["stress_risk_7d"] = p
    # risk band: observed held-out stress rate (Wilson 90 % CI) among records with similar scores
    bands = bundle["risk_bands"]
    b = np.clip(np.searchsorted(bands["p_hi"].values, p, side="left"), 0, len(bands) - 1)
    out["risk_band_lo"] = bands["ci_lo"].values[b]
    out["risk_band_hi"] = bands["ci_hi"].values[b]
    # yield loss: hurdle  E[loss] = P(stress) * E[loss | stress]
    Xs = F[bundle["sev_features"]]
    sev = np.clip(bundle["sev_model"].predict(Xs), 0, 100)
    out["loss_if_stress_pct"] = sev
    out["expected_yield_loss_pct"] = p * sev
    q = bundle["yield_quantile"]
    lo = q["model_lo"].predict(Xs) - q["adj"]
    hi = q["model_hi"].predict(Xs) + q["adj"]
    out["yield_loss_lo_pct"] = np.clip(lo, 0, 100)
    out["yield_loss_hi_pct"] = np.clip(np.maximum(hi, out["yield_loss_lo_pct"]), 0, 100)
    sq = bundle.get("sev_quantile")
    if sq is not None:   # 80 % range of the loss *if* a stress event happens (conformalised on stressed records)
        out["loss_if_stress_lo_pct"] = np.clip(sq["model_lo"].predict(Xs) - sq["adj"], 0, 100)
        out["loss_if_stress_hi_pct"] = np.clip(np.maximum(sq["model_hi"].predict(Xs) + sq["adj"], out["loss_if_stress_lo_pct"]), 0, 100)
    return flag_uncertainty(bundle, F, out)


UNCERTAINTY_TEXT = {
    "weak_evidence": "soil-moisture or canopy reading missing",
    "limited_history": "fewer than 3 readings in plot history",
    "outside_training_range": "a reading lies outside the range the model was trained on",
    "near_capacity_cutoff": "risk is statistically indistinguishable from the queue cut-off",
}


def flag_uncertainty(bundle: dict, F: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """Visible uncertain state. A record is 'uncertain' when its recommendation rests on weak evidence."""
    reasons = pd.DataFrame(index=F.index)
    reasons["weak_evidence"] = F["soil_moisture_pct"].isna() | F["canopy_index"].isna()
    reasons["limited_history"] = F["obs_in_history"] <= 2
    rng = bundle["feature_ranges"]
    ood = np.zeros(len(F), bool)
    for c, (lo_, hi_) in rng.items():
        v = F[c].values
        ood |= (v < lo_) | (v > hi_)
    reasons["outside_training_range"] = ood
    cut = bundle.get("queue_cutoff")
    if cut is None:
        reasons["near_capacity_cutoff"] = False
    else:
        reasons["near_capacity_cutoff"] = (out["risk_band_lo"] <= cut) & (out["risk_band_hi"] >= cut)
    out = out.copy()
    out["uncertain"] = reasons.any(axis=1).values
    names = np.array(reasons.columns)
    R = reasons.values
    out["uncertainty_reasons"] = [";".join(names[row]) for row in R]
    return out


def explain(bundle: dict, F: pd.DataFrame, top: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-record contributions (log-odds) for the risk model.

    Returns (top reason strings, contribution share by evidence type).
    """
    cols = bundle["risk_features"]
    m = bundle["risk_model"]
    X = F[cols]
    if hasattr(m, "booster_"):
        contrib = m.predict(X, pred_contrib=True)[:, :-1]
    else:  # sklearn pipeline: imputer -> scaler -> logistic regression
        Z = m[:-1].transform(X)
        contrib = Z * m[-1].coef_[0]
    C = pd.DataFrame(contrib, columns=cols, index=F.index)
    order = np.argsort(-C.values, axis=1)[:, :top]
    names = np.array(cols)
    reasons = []
    vals = X.values
    for i in range(len(C)):
        parts = []
        for j in order[i]:
            if C.values[i, j] <= 0:
                continue
            v = vals[i, j]
            vtxt = "missing" if pd.isna(v) else f"{v:.3g}"
            parts.append(f"{FEATURE_LABELS.get(names[j], names[j])} = {vtxt}")
        reasons.append(" | ".join(parts) if parts else "No factor raises risk above the average plot")
    R = pd.DataFrame({"top_risk_drivers": reasons}, index=F.index)
    et = pd.Series({c: evidence_type(c) for c in cols})
    share = C.abs().T.groupby(et).sum().T
    share = share.div(share.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    share.columns = [f"evidence_share_{c}" for c in share.columns]
    return R, share


# ----------------------------------------------------------------------------
# Plot groups
# ----------------------------------------------------------------------------
GROUP_FEATURES = ["soil_mean", "canopy_mean", "rain_mean", "temp_mean", "start_growth_day"]


def plot_profiles(F: pd.DataFrame) -> pd.DataFrame:
    """Plot-level condition profile (observations only - no outcomes)."""
    return F.groupby("plot_id").agg(
        farm_id=("farm_id", "first"), crop_type=("crop_type", "first"),
        soil_mean=("soil_moisture_pct", "mean"), canopy_mean=("canopy_index", "mean"),
        rain_mean=("rainfall_mm", "mean"), temp_mean=("air_temperature_c", "mean"),
        start_growth_day=("growth_day", "min"), n_obs=("record_id", "size"),
    )


def assign_groups(bundle: dict, prof: pd.DataFrame) -> pd.DataFrame:
    cl = bundle["cluster"]
    X = cl["scaler"].transform(prof[GROUP_FEATURES].fillna(prof[GROUP_FEATURES].median()))
    d = cl["kmeans"].transform(X)
    lab = d.argmin(axis=1)
    dmin = d.min(axis=1)
    out = pd.DataFrame(index=prof.index)
    out["group_id"] = lab
    out["group_name"] = [cl["names"][k] for k in lab]
    out["distance_to_centre"] = dmin
    out["far_from_centre"] = dmin > cl["dist_cut"]
    return out


def run_pipeline(raw: pd.DataFrame, patches: list):
    """Delivered objects -> (ledger, observations, decision-time features of eligible rows, patch store)."""
    clean, store = clean_fields(raw.reset_index(drop=True), list(patches))
    R = reconcile(clean)
    elig = R.observations[R.observations["eligible"]]
    F = build_features(elig)
    return R.ledger, R.observations, F, store


def wilson_ci(k, n, z: float = 1.645):
    """Wilson score interval (default 90 %)."""
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def daily_capacity_mask(dates: pd.Series, score: np.ndarray, tiebreak: np.ndarray | None = None,
                        share: float = CAPACITY_SHARE) -> np.ndarray:
    """Decision-time queue: each day, review the top `share` of that day's eligible observations."""
    df = pd.DataFrame({"d": pd.to_datetime(dates).values, "s": np.asarray(score),
                       "t": np.zeros(len(score)) if tiebreak is None else np.asarray(tiebreak)})
    df["pos"] = np.arange(len(df))
    df = df.sort_values(["d", "s", "t"], ascending=[True, False, False])
    df["r"] = df.groupby("d").cumcount()
    df["k"] = df.groupby("d")["s"].transform(lambda s: int(np.floor(share * len(s))))
    m = np.zeros(len(df), bool)
    m[df.loc[df["r"] < df["k"], "pos"].values] = True
    return m
