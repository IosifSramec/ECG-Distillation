"""
Statistics for runs grouped as (split, seed).

Seeds of the same split share the test persons, so they are NOT independent:
the independent units are the split means. All CIs and tests below work on those.
"""
import numpy as np
from scipy import stats


def split_means(values, n_splits):
    """values ordered by split, then seed -> one mean per split."""
    return np.asarray(values, dtype=float).reshape(n_splits, -1).mean(axis=1)


def split_level_ci(values, n_splits, n_boot=10000, seed=0):
    """
    95% CIs of the mean over the split means.
    Returns (t-interval, cluster bootstrap percentile interval).
    """
    m = split_means(values, n_splits)
    half = stats.t.ppf(0.975, n_splits - 1) * m.std(ddof=1) / np.sqrt(n_splits)
    rng = np.random.default_rng(seed)
    boot = rng.choice(m, size=(n_boot, n_splits), replace=True).mean(axis=1)
    return (m.mean() - half, m.mean() + half), tuple(np.percentile(boot, [2.5, 97.5]))


def paired_comparison(compressed, baseline, n_splits):
    """
    Paired comparison compressed vs baseline (same split and seed in the same position).
    delta = compressed - baseline per run; the test is a paired t-test on the split-level mean deltas.
    """
    delta = np.asarray(compressed, dtype=float) - np.asarray(baseline, dtype=float)
    d_split = split_means(delta, n_splits)
    (t_lo, t_hi), (b_lo, b_hi) = split_level_ci(delta, n_splits)
    if np.allclose(d_split, d_split[0]):
        p = 1.0 if np.isclose(d_split[0], 0) else 0.0
    else:
        p = float(stats.ttest_1samp(d_split, 0.0).pvalue)
    return {
        "mean_delta": float(delta.mean()),
        "split_deltas": d_split.tolist(),
        "ci_t": (float(t_lo), float(t_hi)),
        "ci_bootstrap": (float(b_lo), float(b_hi)),
        "p_paired_t": p,
        "runs_worse": int((delta > 0).sum()),
        "runs_better": int((delta < 0).sum()),
        "max_abs_delta": float(np.abs(delta).max()),
    }
