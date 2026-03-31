import numpy as np
from brownian_motion import simulate_brownian_motion, get_time_grid

def simulate_gbm(S0, mu, sigma, n_paths, n_steps, dt, seed= None):
    # Simulates stock price paths using Geometric Brownian Motion
    #S(t) = S(0) · exp[(μ − σ²/2)·t + σ·W(t)]
    # S0      = starting stock price (e.g. 100.0)
    # mu      = annual drift rate (e.g. 0.07 means 7% per year)
    # sigma   = annual volatility (e.g. 0.20 means 20% per year)
    # n_paths = number of independent simulations to run
    # n_steps = number of time steps (e.g. 252 = one trading year)
    # dt      = size of each time step (e.g. 1/252 for daily)
    # seed    = set a number for reproducibility
    time_grid = get_time_grid(n_steps,dt) # Step 1: get the time grid [0, dt, 2dt, ..., T]
    # shape is (n_steps + 1,)  e.g. (253,) for daily over one year
    # Step 2: get the Brownian motion paths W(t) from Layer 2
    # shape is (n_paths, n_steps + 1)  e.g. (10000, 253)
    W = simulate_brownian_motion(n_paths, n_steps, dt, seed) # Step 2: simulate Brownian motion paths
    # Step 3: compute the drift component (mu - sigma^2/2) * t
    # this is a 1D array of shape (n_steps + 1,)
    # each entry is the deterministic drift up to time t
    # we subtract sigma^2/2 to correct for the ito convexity effect
    drift = (mu - 0.5 * sigma ** 2) * time_grid
    # Step 4: compute the diffusion component sigma * W(t)
    # W already has shape (n_paths, n_steps + 1)
    # multiplying by a scalar sigma scales every value
    diffusion = sigma * W
    # Step 5: add drift + diffusion
    # drift has shape (n_steps + 1,) and diffusion has shape (n_paths, n_steps + 1)
    # numpy broadcasting automatically adds the drift row to every path
    exponent = drift + diffusion
    # Step 6: apply the exponential and multiply by S0
    # exp(exponent) gives the growth factor for each path at each time
    # multiplying by S0 scales it to actual dollar prices
    prices = S0 * np.exp(exponent)

    return prices

def compute_log_returns(prices):
     # Computes log returns from a price path array
    # log return at step t = log(S(t+1) / S(t)) = log(S(t+1)) - log(S(t))
    #
    # prices shape: (n_paths, n_steps + 1)
    # output shape: (n_paths, n_steps)   <- one fewer column because
    #                                       returns need two prices each

    # np.diff computes the difference between adjacent elements
    # applying it to log prices gives log returns
    # axis=1 means we difference along the time axis (columns), not across paths
    return np.diff(np.log(prices), axis=1)

def compute_normalized_returns(prices, sigma, dt):
    # Normalizes log returns so they have mean~0 and std~1
    # This is useful for comparing return distributions across different sigma values
    #
    # Dividing by sigma*sqrt(dt) removes the effect of volatility and time step
    # so you can compare distributions across different sigma values

    log_returns = compute_log_returns(prices)
    return log_returns / (sigma * np.sqrt(dt))
if __name__ == "__main__":

    print("=" * 55)
    print("LAYER 3 — VERIFICATION TESTS")
    print("=" * 55)

    # shared settings used across all tests
    S0      = 100.0    # starting price $100
    MU      = 0.07     # 7% annual drift
    SIGMA   = 0.20     # 20% annual volatility
    N_PATHS = 10000    # number of simulated paths
    N_STEPS = 252      # one trading year of daily steps
    DT      = 1 / 252  # daily time step
    SEED    = 42

    prices = simulate_gbm(S0, MU, SIGMA, N_PATHS, N_STEPS, DT, SEED)

    # --- Test 1: shape should be (n_paths, n_steps + 1) ---
    print(f"\nTest 1 — Output shape")
    print(f"  Expected : ({N_PATHS}, {N_STEPS + 1})")
    print(f"  Got      : {prices.shape}")

    # --- Test 2: every path must start at S0 ---
    # column 0 is t=0, all prices should equal the starting price exactly
    all_start_at_S0 = np.allclose(prices[:, 0], S0)
    print(f"\nTest 2 — All paths start at S0 = ${S0}")
    print(f"  Expected : True")
    print(f"  Got      : {all_start_at_S0}")
    print(f"  Min start price : {prices[:, 0].min():.4f}")
    print(f"  Max start price : {prices[:, 0].max():.4f}")

    # --- Test 3: all prices must be positive ---
    # GBM can never produce negative prices because exp() is always > 0
    all_positive = np.all(prices > 0)
    print(f"\nTest 3 — All prices positive (GBM guarantee)")
    print(f"  Expected : True")
    print(f"  Got      : {all_positive}")
    print(f"  Lowest price seen : ${prices.min():.4f}")

    # --- Test 4: mean final price should be near S0 * exp(mu * T) ---
    # the theoretical expected price after T=1 year is S0 * exp(mu * 1)
    # this is the mean (not median) of the lognormal distribution
    T                   = N_STEPS * DT          # total time = 1 year
    expected_mean_price = S0 * np.exp(MU * T)   # theory: 100 * exp(0.07) = 107.25
    actual_mean_price   = np.mean(prices[:, -1]) # average final price across all paths
    print(f"\nTest 4 — Mean final price after 1 year")
    print(f"  Expected (theory) : ${expected_mean_price:.4f}")
    print(f"  Got (simulation)  : ${actual_mean_price:.4f}")

    # --- Test 5: median final price should be near S0 * exp((mu - sigma^2/2) * T) ---
    # the median grows at the slower rate mu - sigma^2/2 (the ito correction)
    expected_median_price = S0 * np.exp((MU - 0.5 * SIGMA**2) * T)
    actual_median_price   = np.median(prices[:, -1])
    print(f"\nTest 5 — Median final price after 1 year")
    print(f"  Expected (theory) : ${expected_median_price:.4f}")
    print(f"  Got (simulation)  : ${actual_median_price:.4f}")

    # --- Test 6: log returns should be approximately Gaussian ---
    # compute skewness and excess kurtosis of the log returns
    # for a true Gaussian both should be near zero
    log_rets  = compute_log_returns(prices).flatten()  # flatten all paths into one array
    mean_r    = np.mean(log_rets)
    std_r     = np.std(log_rets)
    skewness  = np.mean(((log_rets - mean_r) / std_r) ** 3)
    kurtosis  = np.mean(((log_rets - mean_r) / std_r) ** 4) - 3  # excess kurtosis
    print(f"\nTest 6 — Log return distribution shape")
    print(f"  Skewness (expected ~0) : {skewness:.4f}")
    print(f"  Excess kurtosis (expected ~0) : {kurtosis:.4f}")

    # --- Test 7: variance of log prices grows linearly with time ---
    # Var[log S(t)] = sigma^2 * t
    # check at t=0.25, t=0.50, t=1.00
    print(f"\nTest 7 — Variance of log prices grows as sigma^2 * t")
    log_prices = np.log(prices)
    for frac, label in [(0.25, "t=0.25"), (0.50, "t=0.50"), (1.00, "t=1.00")]:
        step     = int(frac * N_STEPS)
        expected = SIGMA**2 * frac * T
        actual   = np.var(log_prices[:, step])
        print(f"  {label}  |  Expected: {expected:.6f}  |  Got: {actual:.6f}")

    # --- Test 8: normalized returns should have std near 1 ---
    norm_rets = compute_normalized_returns(prices, SIGMA, DT).flatten()
    print(f"\nTest 8 — Normalized returns std (should be near 1.0)")
    print(f"  Expected : ~1.0000")
    print(f"  Got      : {np.std(norm_rets):.4f}")

    print("\n" + "=" * 55)
    print("All tests done. If numbers match, Layer 3 is working.")
    print("=" * 55)
