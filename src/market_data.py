import numpy as np
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")


def download_prices(ticker, start_date, end_date):
    print(f"Downloading {ticker} from {start_date} to {end_date}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for {ticker}.")

    # handle both old and new yfinance column formats
    if isinstance(data.columns, type(data.columns)) and hasattr(data.columns, 'levels'):
        # MultiIndex columns (newer yfinance)
        if "Adj Close" in data.columns.get_level_values(0):
            prices = data["Adj Close"].iloc[:, 0].values
        else:
            prices = data["Close"].iloc[:, 0].values
    else:
        if "Adj Close" in data.columns:
            prices = data["Adj Close"].values
        else:
            prices = data["Close"].values

    prices = prices.astype(float)
    prices = prices[~np.isnan(prices)]
    dates  = data.index.values

    print(f"  Downloaded {len(prices)} trading days")
    print(f"  Price range : ${prices.min():.2f} to ${prices.max():.2f}")
    print(f"  Date range  : {str(dates[0])[:10]} to {str(dates[-1])[:10]}")

    return prices, dates


def compute_real_log_returns(prices):
    # log return at day t = log(price_t / price_{t-1})
    # formula: r_t = log(p_t) - log(p_{t-1})
    return np.diff(np.log(prices))


def estimate_parameters(log_returns, dt=1/252):
    daily_std  = np.std(log_returns)
    daily_mean = np.mean(log_returns)

    # annualize volatility: sigma = daily_std / sqrt(dt)
    sigma = daily_std / np.sqrt(dt)

    # annualize drift with ito correction: mu = daily_mean/dt + sigma^2/2
    mu    = daily_mean / dt + 0.5 * sigma**2

    print(f"  Estimated annual volatility σ : {sigma*100:.2f}%")
    print(f"  Estimated annual drift     μ : {mu*100:.2f}%")

    return mu, sigma


def compute_real_normalized_returns(log_returns, sigma, dt=1/252):
    # divide by sigma*sqrt(dt) so std becomes 1
    # formula: g = log_return / (sigma * sqrt(dt))
    return log_returns / (sigma * np.sqrt(dt))


def compute_volatility_clustering(log_returns, max_lag=20):
    abs_returns  = np.abs(log_returns)
    abs_mean     = np.mean(abs_returns)
    abs_var      = np.var(abs_returns)

    autocorr_abs = []

    for lag in range(1, max_lag + 1):
        # autocorrelation formula:
        # corr(lag) = mean[(|r_t|-mean)(|r_{t-lag}|-mean)] / variance
        corr = np.mean(
            (abs_returns[lag:]  - abs_mean) *
            (abs_returns[:-lag] - abs_mean)
        ) / abs_var
        autocorr_abs.append(corr)

    return {
        "lags"        : list(range(1, max_lag + 1)),
        "abs_autocorr": autocorr_abs
    }


def compute_rolling_volatility(log_returns, window=20, dt=1/252):
    rolling_vol = []

    for i in range(window, len(log_returns) + 1):
        # take the last 'window' returns up to day i
        window_returns = log_returns[i - window : i]
        # annualize the std: vol = std / sqrt(dt)
        vol = np.std(window_returns) / np.sqrt(dt)
        rolling_vol.append(vol)

    return np.array(rolling_vol)


def real_market_full_analysis(ticker, start_date, end_date, dt=1/252):
    from scipy.stats import norm as scipy_norm

    print("=" * 60)
    print(f"  REAL MARKET ANALYSIS — {ticker}")
    print("=" * 60)

    # step 1 download
    prices, dates = download_prices(ticker, start_date, end_date)

    # step 2 returns
    log_returns = compute_real_log_returns(prices)
    print(f"\n  Total trading days : {len(prices)}")
    print(f"  Total return obs   : {len(log_returns)}")

    # step 3 parameters
    print(f"\n  Parameter Estimates:")
    mu, sigma = estimate_parameters(log_returns, dt)

    # step 4 normalize
    norm_returns = compute_real_normalized_returns(log_returns, sigma, dt)

    # step 5 moments
    mean_r = np.mean(norm_returns)
    std_r  = np.std(norm_returns)
    skew_r = np.mean(((norm_returns - mean_r) / std_r) ** 3)
    kurt_r = np.mean(((norm_returns - mean_r) / std_r) ** 4) - 3

    print(f"\n  Return Distribution Shape:")
    print(f"  {'Mean':<25} {mean_r:.4f}   (GBM = 0)")
    print(f"  {'Std':<25} {std_r:.4f}   (GBM = 1)")
    print(f"  {'Skewness':<25} {skew_r:.4f}   (Gaussian = 0)")
    print(f"  {'Excess Kurtosis':<25} {kurt_r:.4f}   (Gaussian = 0)")

    if kurt_r > 1.0:
        print(f"\n  FAT TAILS CONFIRMED — kurtosis {kurt_r:.2f} >> 0")
    elif kurt_r > 0.3:
        print(f"\n  Moderate fat tails (kurtosis = {kurt_r:.2f})")
    else:
        print(f"\n  Near-Gaussian behavior (kurtosis = {kurt_r:.2f})")

    # step 6 tail probabilities
    print(f"\n  Tail Probabilities:")
    print(f"  {'k':<6} {'Empirical':<14} {'Gaussian':<14} {'Ratio':<10} {'Verdict'}")
    print(f"  {'-'*60}")

    for k in [1, 2, 3, 4, 5]:
        empirical = np.mean(np.abs(norm_returns) > k)
        gaussian  = 2 * (1 - scipy_norm.cdf(k))
        ratio     = empirical / gaussian if gaussian > 0 else np.inf

        if ratio > 3.0:
            verdict = "STRONGLY FAT TAILED"
        elif ratio > 1.5:
            verdict = "Fat tail present"
        elif ratio > 1.1:
            verdict = "Slightly elevated"
        else:
            verdict = "Near Gaussian"

        print(f"  {k:<6} {empirical:<14.6f} {gaussian:<14.6f} {ratio:<10.2f} {verdict}")

    # step 7 volatility clustering
    clustering       = compute_volatility_clustering(log_returns, max_lag=20)
    avg_abs_autocorr = np.mean(clustering["abs_autocorr"])

    print(f"\n  Volatility Clustering:")
    print(f"  Avg |return| autocorr lags 1-20: {avg_abs_autocorr:.4f}")

    if avg_abs_autocorr > 0.05:
        print(f"  VOLATILITY CLUSTERING CONFIRMED")
        print(f"  GBM predicts zero — real market disagrees")
    else:
        print(f"  Weak clustering in this sample")

    print(f"\n{'=' * 60}")

    return {
        "prices"      : prices,
        "dates"       : dates,
        "log_returns" : log_returns,
        "norm_returns": norm_returns,
        "mu"          : mu,
        "sigma"       : sigma,
        "skewness"    : skew_r,
        "kurtosis"    : kurt_r,
        "clustering"  : clustering
    }


if __name__ == "__main__":
    result = real_market_full_analysis(
        ticker     = "AAPL",
        start_date = "2019-01-01",
        end_date   = "2024-01-01"
    )
    print(f"\nmu    : {result['mu']:.4f}")
    print(f"sigma : {result['sigma']:.4f}")
    print(f"skew  : {result['skewness']:.4f}")
    print(f"kurt  : {result['kurtosis']:.4f}")
