# =====================================================================
# market_data.py
# =====================================================================
# Downloads real stock market data from Yahoo Finance
# and prepares it for analysis using the same functions
# you already built in Layers 4 and 5
#
# Think of this module as a bridge between the real world
# and your simulation framework
#
# WHAT THIS MODULE DOES:
#   1. Downloads historical stock prices from the internet
#   2. Computes log returns from those real prices
#   3. Estimates mu and sigma from the real data
#   4. Prepares the data in the same format as simulate_gbm() output
#      so you can feed it into full_analysis() and all plot functions
#
# WHY THIS MATTERS:
#   GBM is a theoretical model. Real markets are messier.
#   This module lets you measure HOW MUCH messier.
#   The gap between GBM and real data is the scientific motivation
#   for the quantum walk model.
# =====================================================================


import numpy as np
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")
# yfinance sometimes throws harmless warnings about data formatting
# suppressing them keeps the output clean


# =====================================================================
# FUNCTION 1 — download_prices
# =====================================================================
# Downloads historical closing prices for a stock ticker
# from Yahoo Finance. Completely free, no API key needed.
# =====================================================================

def download_prices(ticker, start_date, end_date):
    # Downloads adjusted closing prices for a given stock
    #
    # ticker     = stock symbol as a string
    #              e.g. "AAPL" for Apple
    #                   "^GSPC" for S&P 500 index
    #                   "MSFT" for Microsoft
    #                   "TSLA" for Tesla
    #                   "BTC-USD" for Bitcoin
    # start_date = first date to download e.g. "2015-01-01"
    # end_date   = last date to download  e.g. "2024-01-01"
    #
    # We use ADJUSTED closing prices not raw closing prices
    # Adjusted prices account for stock splits and dividends
    # This gives you the true economic return an investor received

    print(f"Downloading {ticker} from {start_date} to {end_date}...")

    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    # yf.download fetches data from Yahoo Finance servers
    # progress=False silences the download progress bar
    # returns a pandas DataFrame with columns:
    #   Open, High, Low, Close, Adj Close, Volume
    # indexed by date

    if data.empty:
        # if yfinance returned nothing (bad ticker or no internet)
        raise ValueError(f"No data returned for {ticker}. Check ticker symbol and dates.")

    # extract the adjusted closing price column
    if "Adj Close" in data.columns:
        prices = data["Adj Close"].values
        # .values converts the pandas Series to a plain numpy array
        # we want a numpy array not a pandas object for consistency
    else:
        # some newer versions of yfinance use "Close" instead
        prices = data["Close"].values

    prices = prices.astype(float)
    # ensure all prices are floating point numbers
    # sometimes yfinance returns mixed types

    prices = prices[~np.isnan(prices)]
    # remove any NaN (Not a Number) values
    # NaN appears when the market was closed on a specific date
    # or when data is missing
    # ~ means "not" so ~np.isnan means "keep the non-NaN values"

    dates = data.index.values
    # store the dates too — useful for labeling plots

    print(f"  Downloaded {len(prices)} trading days of data")
    print(f"  Price range: ${prices.min():.2f} to ${prices.max():.2f}")
    print(f"  Date range:  {str(dates[0])[:10]} to {str(dates[-1])[:10]}")

    return prices, dates
    # returns:
    #   prices = 1D numpy array of adjusted closing prices
    #   dates  = 1D array of date labels


# =====================================================================
# FUNCTION 2 — compute_real_log_returns
# =====================================================================
# Computes log returns from real price data
# Same mathematical operation as compute_log_returns() in Layer 3
# but designed for 1D real-world data instead of 2D simulated data
# =====================================================================

def compute_real_log_returns(prices):
    # prices = 1D array of stock prices [p0, p1, p2, ..., pN]
    #
    # Log return at day t:
    # r_t = log(p_t / p_{t-1}) = log(p_t) - log(p_{t-1})
    #
    # WHY LOG RETURNS:
    # If stock goes 100 → 105 → 98
    # Regular return: +5%, -6.67%  (these do not add up cleanly)
    # Log return:     +4.88%, -6.90%  (these ADD: 4.88 - 6.90 = -2.02%)
    # Check: log(98/100) = -2.02%  ✓
    # Log returns are ADDITIVE — this makes statistics clean

    log_returns = np.diff(np.log(prices))
    # np.log(prices) takes the natural log of every price
    # np.diff(...) computes the difference between adjacent elements
    # result[i] = log(prices[i+1]) - log(prices[i])
    # shape: (N-1,) — one fewer value than the price array

    return log_returns
    # returns 1D array of log returns


# =====================================================================
# FUNCTION 3 — estimate_parameters
# =====================================================================
# Estimates mu and sigma from real historical return data
# These are the parameters you will use for GBM comparison
#
# The key principle: use the SAME data to estimate parameters
# that you use for comparison. This makes the comparison fair.
# =====================================================================

def estimate_parameters(log_returns, dt=1/252):
    # log_returns = 1D array of daily log returns
    # dt          = time step size (1/252 for daily data)
    #
    # ESTIMATING SIGMA (volatility):
    # sigma = std(log_returns) / sqrt(dt)
    # We divide by sqrt(dt) to annualize the daily std
    #
    # THE MATH:
    # daily std = sigma * sqrt(dt)    (from GBM theory)
    # so: sigma = daily_std / sqrt(dt)
    #           = daily_std * sqrt(252)
    # This converts daily volatility to annual volatility

    daily_std = np.std(log_returns)
    # standard deviation of daily log returns
    # for typical stocks this is around 0.010 to 0.025

    sigma = daily_std / np.sqrt(dt)
    # annualize by dividing by sqrt(dt)
    # equivalent to multiplying by sqrt(252)

    # ESTIMATING MU (drift):
    # The mean log return per day = (mu - sigma^2/2) * dt
    # So: mu = mean(log_returns)/dt + sigma^2/2
    # We add sigma^2/2 to correct for the Ito term

    daily_mean = np.mean(log_returns)
    # average daily log return

    mu = daily_mean / dt + 0.5 * sigma**2
    # annualize and add back the Ito correction
    # this gives you the true drift parameter mu

    print(f"  Estimated annual volatility σ : {sigma*100:.2f}%")
    print(f"  Estimated annual drift     μ : {mu*100:.2f}%")
    print(f"  Daily std                    : {daily_std*100:.4f}%")
    print(f"  Daily mean                   : {daily_mean*100:.4f}%")

    return mu, sigma
    # returns annualized mu and sigma
    # feed these directly into simulate_gbm() for fair comparison


# =====================================================================
# FUNCTION 4 — compute_real_normalized_returns
# =====================================================================
# Normalizes real log returns so mean=0 and std=1
# This is the same normalization as compute_normalized_returns()
# in Layer 3 — divides by sigma * sqrt(dt)
# After this, you can directly compare real data to N(0,1)
# =====================================================================

def compute_real_normalized_returns(log_returns, sigma, dt=1/252):
    # log_returns = 1D array of real daily log returns
    # sigma       = estimated annual volatility (from estimate_parameters)
    # dt          = time step size

    normalized = log_returns / (sigma * np.sqrt(dt))
    # divide every return by sigma * sqrt(dt)
    # this scales returns to have std = 1
    # now you can directly overlay a N(0,1) curve for comparison

    return normalized
    # returns 1D array with mean ≈ 0 and std ≈ 1


# =====================================================================
# FUNCTION 5 — compute_volatility_clustering
# =====================================================================
# Measures volatility clustering — the tendency of large moves
# to be followed by large moves (and small by small)
#
# This is the signature of NON-i.i.d. behavior in real markets
# GBM CANNOT produce this — it assumes independent returns
# The quantum walk CAN produce this via interference effects
#
# HOW TO MEASURE IT:
# Compute autocorrelation of ABSOLUTE returns at many lags
# If abs_return(t) and abs_return(t-lag) are correlated,
# volatility is clustering — big days follow big days
# =====================================================================

def compute_volatility_clustering(log_returns, max_lag=20):
    # log_returns = 1D array of real log returns
    # max_lag     = how many days back to check for clustering

    abs_returns  = np.abs(log_returns)
    # take absolute value of every return
    # |+0.05| = 0.05 (big up day)
    # |-0.04| = 0.04 (big down day)
    # both are "big days" regardless of direction
    # this strips the sign and keeps only magnitude

    abs_mean = np.mean(abs_returns)
    abs_var  = np.var(abs_returns)
    # mean and variance of absolute returns
    # needed for the autocorrelation formula

    autocorr_abs = []
    # will store autocorrelation at each lag

    for lag in range(1, max_lag + 1):
        # for each lag from 1 to max_lag days

        # autocorrelation formula:
        # corr(lag) = mean[(|r_t| - mean)(|r_{t-lag}| - mean)] / variance
        corr = np.mean(
            (abs_returns[lag:] - abs_mean) *
            (abs_returns[:-lag] - abs_mean)
        ) / abs_var
        # abs_returns[lag:]  = absolute returns from day 'lag' onwards
        # abs_returns[:-lag] = absolute returns up to 'lag' days before end
        # these two arrays are aligned so we compare day t with day t-lag
        # multiply their deviations from mean and average
        # divide by variance to normalize between -1 and +1

        autocorr_abs.append(corr)

    return {
        "lags"        : list(range(1, max_lag + 1)),
        "abs_autocorr": autocorr_abs
        # positive values = volatility clustering (big follows big)
        # near zero = no clustering (like GBM assumes)
        # real markets show positive values persisting for many lags
    }


# =====================================================================
# FUNCTION 6 — compute_rolling_volatility
# =====================================================================
# Computes rolling 20-day volatility over time
# This shows how volatility CHANGES over time — something GBM cannot model
#
# Rolling volatility = std of log returns over last 20 days
# Computed at every point in time → gives a time series of volatility
#
# In real markets this line spikes during crises and drops during
# calm periods — this is volatility clustering made visible
# =====================================================================

def compute_rolling_volatility(log_returns, window=20, dt=1/252):
    # log_returns = 1D array of real log returns
    # window      = number of days to look back (20 trading days ≈ 1 month)
    # dt          = time step for annualization

    rolling_vol = []
    # will store one volatility estimate per day

    for i in range(window, len(log_returns) + 1):
        # for each day starting from day 'window' onwards
        # i goes from 20 to len(log_returns)

        window_returns = log_returns[i - window : i]
        # slice the last 'window' returns up to day i
        # e.g. if window=20 and i=100: take returns[80:100]
        # this is the "rolling window" of 20 most recent days

        vol = np.std(window_returns) / np.sqrt(dt)
        # compute std of those 20 returns and annualize
        # this is the realized volatility over the last month

        rolling_vol.append(vol)

    return np.array(rolling_vol)
    # returns 1D array of rolling volatility estimates
    # length = len(log_returns) - window + 1
    # plotting this over time shows volatility clustering visually


# =====================================================================
# FUNCTION 7 — real_market_full_analysis
# =====================================================================
# Runs the COMPLETE analysis on real market data and prints
# a comprehensive report comparing it to GBM expectations
#
# This is the master function for the real data section
# =====================================================================

def real_market_full_analysis(ticker, start_date, end_date, dt=1/252):
    # ticker     = stock symbol e.g. "AAPL"
    # start_date = e.g. "2015-01-01"
    # end_date   = e.g. "2024-01-01"
    # dt         = time step (1/252 for daily)

    print("=" * 60)
    print(f"  REAL MARKET ANALYSIS — {ticker}")
    print("=" * 60)

    # --- Step 1: download prices ---
    prices, dates = download_prices(ticker, start_date, end_date)

    # --- Step 2: compute returns ---
    log_returns = compute_real_log_returns(prices)
    print(f"\n  Total trading days : {len(prices)}")
    print(f"  Total return obs   : {len(log_returns)}")

    # --- Step 3: estimate parameters ---
    print(f"\n  Parameter Estimates:")
    mu, sigma = estimate_parameters(log_returns, dt)

    # --- Step 4: normalize returns ---
    norm_returns = compute_real_normalized_returns(log_returns, sigma, dt)

    # --- Step 5: compute moments ---
    mean_r  = np.mean(norm_returns)
    std_r   = np.std(norm_returns)
    skew_r  = np.mean(((norm_returns - mean_r) / std_r) ** 3)
    kurt_r  = np.mean(((norm_returns - mean_r) / std_r) ** 4) - 3
    # compute the four moments manually
    # same formulas as compute_moments() in Layer 4
    # but applied to 1D real data instead of 2D simulated data

    print(f"\n  Return Distribution Shape:")
    print(f"  {'Mean':<25} {mean_r:.4f}   (GBM = 0)")
    print(f"  {'Std':<25} {std_r:.4f}   (GBM = 1)")
    print(f"  {'Skewness':<25} {skew_r:.4f}   (GBM = 0, Gaussian = 0)")
    print(f"  {'Excess Kurtosis':<25} {kurt_r:.4f}   (GBM = 0, Gaussian = 0)")

    # interpret kurtosis
    if kurt_r > 1.0:
        print(f"\n  ✓ FAT TAILS CONFIRMED")
        print(f"    Excess kurtosis {kurt_r:.2f} >> 0")
        print(f"    Extreme events are {kurt_r/3:.1f}x more likely than GBM predicts")
    elif kurt_r > 0.3:
        print(f"\n  ~ Moderate fat tails detected (kurtosis = {kurt_r:.2f})")
    else:
        print(f"\n  ~ Near-Gaussian behavior (kurtosis = {kurt_r:.2f})")

    # --- Step 6: tail probabilities ---
    from scipy.stats import norm as scipy_norm

    print(f"\n  Tail Probabilities (|return| > k std devs):")
    print(f"  {'k':<6} {'Empirical':<14} {'Gaussian':<14} {'Ratio':<10} {'Verdict'}")
    print(f"  {'-'*60}")

    for k in [1, 2, 3, 4, 5]:
        empirical = np.mean(np.abs(norm_returns) > k)
        # fraction of real returns beyond k standard deviations

        gaussian  = 2 * (1 - scipy_norm.cdf(k))
        # what Gaussian predicts at this threshold

        ratio     = empirical / gaussian if gaussian > 0 else np.inf
        # how many times more frequent than Gaussian

        if ratio > 3.0:
            verdict = "STRONGLY FAT TAILED"
        elif ratio > 1.5:
            verdict = "Fat tail present"
        elif ratio > 1.1:
            verdict = "Slightly elevated"
        else:
            verdict = "Near Gaussian"

        print(f"  {k:<6} {empirical:<14.6f} {gaussian:<14.6f} {ratio:<10.2f} {verdict}")

    # --- Step 7: volatility clustering ---
    clustering = compute_volatility_clustering(log_returns, max_lag=20)
    avg_abs_autocorr = np.mean(clustering["abs_autocorr"])

    print(f"\n  Volatility Clustering (|return| autocorrelation):")
    print(f"  Avg abs-return autocorr lags 1-20: {avg_abs_autocorr:.4f}")
    if avg_abs_autocorr > 0.05:
        print(f"  ✓ VOLATILITY CLUSTERING CONFIRMED")
        print(f"    Large moves tend to follow large moves")
        print(f"    GBM predicts zero autocorrelation — real market disagrees")
    else:
        print(f"  ~ Weak volatility clustering in this sample")

    print(f"\n{'=' * 60}")

    return {
        "prices"       : prices,
        "dates"        : dates,
        "log_returns"  : log_returns,
        "norm_returns" : norm_returns,
        "mu"           : mu,
        "sigma"        : sigma,
        "skewness"     : skew_r,
        "kurtosis"     : kurt_r,
        "clustering"   : clustering
    }
    # returns everything packaged in one dictionary
    # use this in the notebook for plotting


# =====================================================================
# VERIFICATION BLOCK
# =====================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("MARKET DATA MODULE — VERIFICATION TEST")
    print("=" * 60)

    # test with Apple stock over 5 years
    result = real_market_full_analysis(
        ticker     = "AAPL",
        start_date = "2019-01-01",
        end_date   = "2024-01-01"
    )

    print(f"\nKey numbers extracted:")
    print(f"  mu    : {result['mu']:.4f}")
    print(f"  sigma : {result['sigma']:.4f}")
    print(f"  skew  : {result['skewness']:.4f}")
    print(f"  kurt  : {result['kurtosis']:.4f}")
    print(f"\nData ready for notebook analysis.")
