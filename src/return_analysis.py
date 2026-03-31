from math import log

import numpy as np
from gbm_simulator import simulate_gbm, compute_log_returns, compute_normalized_returns 
# -------------------------------------------------------
# LAYER 4 - Return Analysis
# Takes price arrays from Layer 3 and extracts
# statistical properties of the return distribution.
#
# This module works identically for GBM prices AND
# quantum walk prices - that is the whole point.
# Feed either model's output in, get the same stats out.
# -------------------------------------------------------
def compute_moments(returns):
    # Computes the four key statistical moments of a return distribution
    # Works on any 1D or 2D array - flattens everything first
    #
    # returns = array of log returns (can be from any model)
    r = returns.flatten() # flatten to 1D for moment calculations
    mean = np.mean(r)
    std = np.std(r)
    skew = np.mean(((r - mean)/std)**3) # skewness formula
    kurt = np.mean(((r - mean)/std)**4) - 3 # kurtosis formula # fourth standardized moment minus 3
    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "kurtosis": kurt # excess kurtosis, Gaussian = 0
    }
def compute_variance_over_time(prices):
     # Computes the variance of log prices at each time step
    # across all paths - this gives you the variance term structure
    #
    # prices shape : (n_paths, n_steps + 1)
    # output shape : (n_steps + 1,)  one variance per time point
    #
    # For GBM theory says this should equal sigma^2 * t
    # For quantum walk this will scale as t^2 (ballistic diffusion)
    # - that difference is the key comparison in the paper
    log_prices = np.log(prices) # take log of prices to get log prices
      # np.var with axis=0 computes variance across paths at each time step
    return np.var(log_prices, axis=0)
def compute_tail_probabilities(normalized_returns, thresholds):
      # Measures how often extreme returns occur
    # Compares empirical frequency against Gaussian prediction
    #
    # normalized_returns = returns divided by sigma*sqrt(dt) so std=1
    # thresholds         = list of sigma multiples e.g. [1, 2, 3, 4, 5]
    from scipy.stats import norm
    r = normalized_returns.flatten() # flatten to 1D for counting
    results = {}
    for k in thresholds:
        # empirical: fraction of returns beyond k standard deviations
        empirical = np.mean(np.abs(r) > k)

        # theoretical gaussian prediction
        gaussian = 2 * (1 - norm.cdf(k))

        # ratio tells you how many times more frequent extreme events are
        # vs what gaussian predicts. ratio > 1 means fatter tails than gaussian
        ratio = empirical / gaussian if gaussian > 0 else np.inf

        results[k] = {
            "empirical" : empirical,
            "gaussian"  : gaussian,
            "ratio"     : ratio
        }
    return results
def compute_autocorrelation(returns, max_lag):
        # Computes autocorrelation of returns at multiple lags
    # Also computes autocorrelation of ABSOLUTE returns
    #
    # Under GBM both should be near zero - i.i.d. assumption
    # Real market data shows near-zero return autocorr but
    # POSITIVE absolute return autocorr (volatility clustering)
    #
    # returns  shape : (n_paths, n_steps)
    # max_lag        : how many lags to compute e.g. 20
    r     = returns.flatten()
    r_abs = np.abs(r)

    # compute mean once
    r_mean     = np.mean(r)
    r_abs_mean = np.mean(r_abs)

    # variance for normalization
    r_var     = np.var(r)
    r_abs_var = np.var(r_abs)

    autocorr     = []
    autocorr_abs = []

    for lag in range(1, max_lag + 1):
        # correlation between r[t] and r[t-lag]
        # we do this by taking the series minus its mean
        # then computing the average product at the given lag
        r_corr     = np.mean((r[lag:] - r_mean) * (r[:-lag] - r_mean)) / r_var
        r_abs_corr = np.mean((r_abs[lag:] - r_abs_mean) * (r_abs[:-lag] - r_abs_mean)) / r_abs_var

        autocorr.append(r_corr)
        autocorr_abs.append(r_abs_corr)

    return {
        "lags"         : list(range(1, max_lag + 1)),
        "returns"      : autocorr,       # should be ~0 for GBM
        "abs_returns"  : autocorr_abs    # should be ~0 for GBM
    }
def compute_return_percentiles(normalized_returns, percentiles):
    # Computes specific percentiles of the return distribution
    # Useful for comparing tails between models
    #
    # percentiles = list like [1, 5, 25, 50, 75, 95, 99]

    r = normalized_returns.flatten()
    result = {}
    for p in percentiles:
        result[p] = np.percentile(r, p)
    return result
def full_analysis(prices, sigma, dt, label="Model"):
    # Runs all analysis functions on a price array
    # and prints a clean summary report
    #
    # label = string to identify which model produced these prices
    #         e.g. "GBM" or "Quantum Walk"

    print(f"\n{'=' * 55}")
    print(f"  ANALYSIS REPORT — {label}")
    print(f"{'=' * 55}")

    # --- moments ---
    log_rets  = compute_log_returns(prices)
    norm_rets = compute_normalized_returns(prices, sigma, dt)
    moments   = compute_moments(log_rets)

    print(f"\n  Return Distribution Moments")
    print(f"  {'Mean':<20} {moments['mean']:.6f}")
    print(f"  {'Std deviation':<20} {moments['std']:.6f}")
    print(f"  {'Skewness':<20} {moments['skewness']:.4f}   (Gaussian = 0)")
    print(f"  {'Excess kurtosis':<20} {moments['kurtosis']:.4f}   (Gaussian = 0)")

    # --- tail probabilities ---
    tails = compute_tail_probabilities(norm_rets, thresholds=[1, 2, 3, 4, 5])

    print(f"\n  Tail Probabilities  (|return| > k standard deviations)")
    print(f"  {'k':<6} {'Empirical':<14} {'Gaussian':<14} {'Ratio'}")
    print(f"  {'-'*46}")
    for k, vals in tails.items():
        print(f"  {k:<6} {vals['empirical']:<14.6f} {vals['gaussian']:<14.6f} {vals['ratio']:.2f}x")

    # --- percentiles ---
    pcts = compute_return_percentiles(norm_rets, [1, 5, 25, 50, 75, 95, 99])

    print(f"\n  Return Percentiles (normalized)")
    print(f"  {'1st':<8} {pcts[1]:.4f}")
    print(f"  {'5th':<8} {pcts[5]:.4f}")
    print(f"  {'25th':<8} {pcts[25]:.4f}")
    print(f"  {'50th':<8} {pcts[50]:.4f}")
    print(f"  {'75th':<8} {pcts[75]:.4f}")
    print(f"  {'95th':<8} {pcts[95]:.4f}")
    print(f"  {'99th':<8} {pcts[99]:.4f}")

    print(f"\n{'=' * 55}\n")

    return {
        "moments"     : moments,
        "tails"       : tails,
        "percentiles" : pcts
    }


# -------------------------------------------------------
# RUN THIS FILE DIRECTLY TO CHECK EVERYTHING WORKS
# python return_analysis.py
# -------------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("LAYER 4 — VERIFICATION TESTS")
    print("=" * 55)

    # shared settings
    S0      = 100.0
    MU      = 0.07
    SIGMA   = 0.20
    N_PATHS = 10000
    N_STEPS = 252
    DT      = 1 / 252
    SEED    = 42

    prices    = simulate_gbm(S0, MU, SIGMA, N_PATHS, N_STEPS, DT, SEED)
    log_rets  = compute_log_returns(prices)
    norm_rets = compute_normalized_returns(prices, SIGMA, DT)

    # --- Test 1: moments ---
    moments = compute_moments(log_rets)
    print(f"\nTest 1 — Return moments")
    print(f"  Mean     (expected ~{(MU - 0.5*SIGMA**2)*DT:.6f}) : {moments['mean']:.6f}")
    print(f"  Std      (expected ~{SIGMA*np.sqrt(DT):.6f}) : {moments['std']:.6f}")
    print(f"  Skewness (expected ~0)        : {moments['skewness']:.4f}")
    print(f"  Kurtosis (expected ~0)        : {moments['kurtosis']:.4f}")

    # --- Test 2: variance term structure ---
    variances = compute_variance_over_time(prices)
    time_grid = np.linspace(0, N_STEPS * DT, N_STEPS + 1)

    print(f"\nTest 2 — Variance grows as sigma^2 * t")
    for frac, label in [(0.25, "t=0.25"), (0.50, "t=0.50"), (1.00, "t=1.00")]:
        step     = int(frac * N_STEPS)
        expected = SIGMA**2 * frac
        actual   = variances[step]
        print(f"  {label}  |  Expected: {expected:.6f}  |  Got: {actual:.6f}")

    # --- Test 3: tail probabilities ---
    tails = compute_tail_probabilities(norm_rets, thresholds=[1, 2, 3])
    print(f"\nTest 3 — Tail probabilities vs Gaussian")
    print(f"  {'k':<6} {'Empirical':<14} {'Gaussian':<14} {'Ratio'}")
    for k, vals in tails.items():
        print(f"  {k:<6} {vals['empirical']:<14.6f} {vals['gaussian']:<14.6f} {vals['ratio']:.2f}x")
    print(f"  Ratios should all be close to 1.0x for GBM")

    # --- Test 4: autocorrelation near zero ---
    autocorr = compute_autocorrelation(log_rets, max_lag=5)
    print(f"\nTest 4 — Return autocorrelation (should be ~0 for GBM)")
    for lag, val in zip(autocorr["lags"], autocorr["returns"]):
        print(f"  Lag {lag} : {val:.4f}")

    # --- Test 5: full report ---
    full_analysis(prices, SIGMA, DT, label="GBM")

    print("=" * 55)
    print("All tests done. If numbers match, Layer 4 is working.")
    print("=" * 55)