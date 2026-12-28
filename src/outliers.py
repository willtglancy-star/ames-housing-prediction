"""Outlier rules and retrospective diagnostic comparisons.

Only the cross-fitted residual MAD rule is used for automatic removal.
The other statistics describe the historical list; they are not evidence of errors.
"""
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import hypergeom
from sklearn.model_selection import KFold

from .models import HousingModel, make_encoder, SEED
from .preprocessing import HousingPreprocessor, MANUAL_IDS


def robust_flags(residuals, threshold=3.5):
    """Scaled MAD (normal-consistency factor), applied to absolute centered residuals."""
    residuals = np.asarray(residuals)
    center = np.median(residuals)
    scale = 1.4826 * np.median(np.abs(residuals - center))
    score = np.abs(residuals - center) / scale if scale > 0 else np.zeros(len(residuals))
    return score > threshold, score


def training_only_flags(x, y, n_splits=4):
    """Cross-fit within the outer training fold; its validation set is never passed in."""
    residuals = np.empty(len(x))
    inner = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in inner.split(x):
        model = HousingModel("ridge").fit(x.iloc[tr], y[tr])
        residuals[va] = y[va] - model.predict(x.iloc[va])
    return robust_flags(residuals)[0]


def influence_diagnostics(x, y):
    """Retrospective OLS leverage, internally studentized residuals, Cook's distance.

    QR identifies the numerical column space despite perfect dummy-variable aliases.
    These in-sample, model-dependent statistics are descriptive, not an error test.
    """
    prep = HousingPreprocessor()
    d = prep.fit_transform(x)
    z = make_encoder(prep, scale=True).fit_transform(d)
    a = np.column_stack((np.ones(len(z)), z))
    q, r, _ = qr(a, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(r)) > abs(r[0, 0]) * 1e-9))
    basis = q[:, :rank]
    fitted = basis @ (basis.T @ y)
    residuals = y - fitted
    h = np.sum(basis**2, axis=1)
    safe = np.maximum(1 - h, 1e-12)
    sigma = np.sqrt(np.sum(residuals**2) / (len(y) - rank))
    studentized = residuals / (sigma * np.sqrt(safe))
    cook = studentized**2 * h / (rank * safe)
    # Rare singleton categories may have leverage ~1; flag undefined diagnostics separately.
    studentized[h >= 1 - 1e-9] = np.nan
    cook[h >= 1 - 1e-9] = np.nan
    return h, studentized, cook, rank


def overlap_summary(ids, flag_sets):
    manual = np.isin(ids, list(MANUAL_IDS))
    rows = []
    for name, flags in flag_sets.items():
        count = int(np.sum(flags))
        overlap = int(np.sum(manual & flags))
        rows.append({
            "method": name, "flagged": count, "manual": int(manual.sum()),
            "overlap": overlap, "expected_random_overlap": count * manual.sum() / len(ids),
            "jaccard": overlap / max(1, np.sum(manual | flags)),
            "random_overlap_tail_reference": float(hypergeom.sf(overlap-1, len(ids), int(manual.sum()), count)),
        })
    return pd.DataFrame(rows)
