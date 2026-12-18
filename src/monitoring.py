"""
Operational Monitoring Analytics for RootLens.

Pure, dependency-light functions for the operational dashboard:
error-rate aggregation and prediction-drift detection. Nothing here touches the
database or the web framework — every function takes plain rows/arrays and
returns plain dicts/scores, so the logic can be unit-tested in isolation.

Two public entry points:

``error_summary(events)``
    Aggregate request-event rows into totals, an error rate, a per-day series,
    and a breakdown by error type.

``drift_report(feature_rows, window, min_samples)``
    Compare the most recent ``window`` predictions against the ``window``
    immediately preceding them (a rolling-window baseline) and report PSI-based
    drift for root length and confidence, plus a germination-rate delta.

Design choices:
- Rolling-window baseline (no stored reference needed).
- PSI as the drift metric, with the conventional 0.10 / 0.25 bands.
- A minimum sample floor below which a metric reports ``insufficient_data``
  rather than a misleading score.
These live as module constants so they are easy to tune in one place.
"""

from collections import Counter

import numpy as np

# --- Tunable thresholds --------------------------
WINDOW_PREDICTIONS = 50  # predictions per window (reference vs current)
MIN_SAMPLES = 30  # min observations per window before PSI is trusted
PSI_MODERATE = 0.10  # >= this → moderate drift
PSI_SIGNIFICANT = 0.25  # >= this → significant drift
_EPS = 1e-6  # floor for bin proportions (avoids log(0) / div0)


# ===========================================================================
# Error-rate aggregation
# ===========================================================================
def error_summary(events):
    """Aggregate request-event rows into operational error metrics.

    :param events: Rows from ``database.get_all_request_events()``. Each row is
        a mapping with at least ``status`` ('success' | 'error'),
        ``error_type`` (str or None), and ``occurred_at`` (ISO datetime str).
    :type events: list[dict]
    :returns: ``{total_attempts, total_errors, error_rate, over_time,
        breakdown}`` where ``over_time`` is a chronological list of
        ``{date, attempts, errors}`` and ``breakdown`` maps error_type → count.
    :rtype: dict
    """
    total_attempts = len(events)
    total_errors = sum(1 for e in events if e.get("status") == "error")
    error_rate = (total_errors / total_attempts) if total_attempts else 0.0

    # Per-day attempts/errors (group on the date portion of occurred_at).
    per_day = {}
    for e in events:
        day = (e.get("occurred_at") or "")[:10]
        bucket = per_day.setdefault(day, {"date": day, "attempts": 0, "errors": 0})
        bucket["attempts"] += 1
        if e.get("status") == "error":
            bucket["errors"] += 1
    over_time = [per_day[d] for d in sorted(per_day)]

    breakdown = dict(
        Counter(
            e.get("error_type") or "unknown"
            for e in events
            if e.get("status") == "error"
        )
    )

    return {
        "total_attempts": total_attempts,
        "total_errors": total_errors,
        "error_rate": round(error_rate, 4),
        "over_time": over_time,
        "breakdown": breakdown,
    }


# ===========================================================================
# Drift detection (PSI, rolling window)
# ===========================================================================
def band(psi_value):
    """Map a PSI value to a categorical drift band."""
    if psi_value < PSI_MODERATE:
        return "none"
    if psi_value < PSI_SIGNIFICANT:
        return "moderate"
    return "significant"


def _quantile_cuts(reference, n_bins=10):
    """Interior bin edges from the reference distribution's quantiles.

    Quantile (rather than fixed-width) bins keep each reference bin populated,
    which is the standard basis for PSI. Returns the interior cut points only;
    values beyond the reference range fall into the end bins via ``digitize``.
    """
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.unique(np.quantile(reference, qs))


def _proportions(values, cuts):
    """Fraction of ``values`` falling into each bin defined by ``cuts``."""
    idx = np.digitize(values, cuts)
    counts = np.bincount(idx, minlength=len(cuts) + 1).astype(float)
    total = counts.sum()
    if total == 0:
        return np.full(len(counts), 1.0 / len(counts))
    return counts / total


def psi(reference, current, n_bins=10):
    """Population Stability Index between two samples.

    :param reference: Baseline sample (1D array-like of floats).
    :param current: Comparison sample (1D array-like of floats).
    :param n_bins: Number of quantile bins built from the reference.
    :returns: PSI score (>= 0; higher = more drift). Returns 0.0 if the
        reference is degenerate (a single distinct value).
    :rtype: float
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    cuts = _quantile_cuts(reference, n_bins)
    if cuts.size == 0:
        # Reference has no spread → no meaningful bins to compare against.
        return 0.0
    r = np.clip(_proportions(reference, cuts), _EPS, None)
    c = np.clip(_proportions(current, cuts), _EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _drift_metric(reference, current, min_samples):
    """PSI + band for one variable, or an insufficient-data marker."""
    ref_n, cur_n = len(reference), len(current)
    if min(ref_n, cur_n) < min_samples:
        return {
            "status": "insufficient_data",
            "reference_n": ref_n,
            "current_n": cur_n,
        }
    score = psi(reference, current)
    return {
        "status": "ok",
        "psi": round(score, 4),
        "band": band(score),
        "reference_n": ref_n,
        "current_n": cur_n,
    }


def _germination_metric(ref_rows, cur_rows, min_samples):
    """Germination-rate delta between windows (a proportion, not PSI).

    Germination is the share of lanes with a positive root length. A simple
    absolute-change delta is more appropriate for a single proportion than PSI;
    bands mirror the PSI bands so the UI can treat all drift signals uniformly.
    """
    if len(ref_rows) < min_samples or len(cur_rows) < min_samples:
        return {
            "status": "insufficient_data",
            "reference_n": len(ref_rows),
            "current_n": len(cur_rows),
        }
    ref_rate = sum(1 for r in ref_rows if r["length_px"] > 0) / len(ref_rows)
    cur_rate = sum(1 for r in cur_rows if r["length_px"] > 0) / len(cur_rows)
    delta = cur_rate - ref_rate
    return {
        "status": "ok",
        "reference_rate": round(ref_rate, 4),
        "current_rate": round(cur_rate, 4),
        "delta": round(delta, 4),
        "band": band(abs(delta)),
        "reference_n": len(ref_rows),
        "current_n": len(cur_rows),
    }


def drift_report(feature_rows, window=WINDOW_PREDICTIONS, min_samples=MIN_SAMPLES):
    """Rolling-window drift report over recent predictions.

    Splits predictions into a *current* window (most recent ``window``
    predictions) and a *reference* window (the ``window`` immediately before
    it), then measures drift on root-length and confidence distributions and
    the germination rate.

    :param feature_rows: Rows from ``database.get_features_over_time()`` — one
        per lane, each a mapping with ``prediction_id``, ``predicted_at``,
        ``length_px`` and ``confidence``. Order is not assumed; rows are sorted
        here defensively.
    :type feature_rows: list[dict]
    :param window: Number of predictions per window.
    :param min_samples: Minimum lane observations per window for a trusted PSI.
    :returns: ``{root_length, confidence, germination, window}`` where each
        metric is an ``ok`` result or an ``insufficient_data`` marker.
    :rtype: dict
    """
    rows = sorted(
        feature_rows,
        key=lambda r: (
            r.get("predicted_at") or "",
            r.get("prediction_id") or 0,
        ),
    )

    # Distinct prediction ids in chronological order of first appearance.
    ordered_ids = []
    seen = set()
    for r in rows:
        pid = r.get("prediction_id")
        if pid not in seen:
            seen.add(pid)
            ordered_ids.append(pid)

    insufficient = {
        "status": "insufficient_data",
        "reference_n": 0,
        "current_n": 0,
    }
    # Need at least two windows' worth of predictions to compare.
    if len(ordered_ids) < 2:
        return {
            "root_length": dict(insufficient),
            "confidence": dict(insufficient),
            "germination": dict(insufficient),
            "window": window,
        }

    current_ids = set(ordered_ids[-window:])
    reference_ids = set(ordered_ids[-2 * window : -window])

    cur_rows = [r for r in rows if r.get("prediction_id") in current_ids]
    ref_rows = [r for r in rows if r.get("prediction_id") in reference_ids]

    # Length & confidence drift use germinated lanes only (length > 0); a
    # zero-length lane has no root to measure and its confidence is 0.0.
    ref_len = [r["length_px"] for r in ref_rows if r["length_px"] > 0]
    cur_len = [r["length_px"] for r in cur_rows if r["length_px"] > 0]
    ref_conf = [r["confidence"] for r in ref_rows if r["length_px"] > 0]
    cur_conf = [r["confidence"] for r in cur_rows if r["length_px"] > 0]

    return {
        "root_length": _drift_metric(ref_len, cur_len, min_samples),
        "confidence": _drift_metric(ref_conf, cur_conf, min_samples),
        "germination": _germination_metric(ref_rows, cur_rows, min_samples),
        "window": window,
    }
