# =====================================================================
# quantum_walk_phase.py — The Quantum Walk Model (Phase Decoherence)
# =====================================================================
#
# WHAT THIS FILE DOES:
# This is an alternative implementation of the quantum walk model
# using the "Phase Decoherence" method from Section 3.2, Eq (22)
# of De Backer et al. (2024). 
#
# Instead of randomly breaking physical links on the grid, this
# method randomly shifts the phase of the quantum coin at each 
# time step. This destroys the quantum interference between paths,
# driving the transition from a pure quantum walk to a classical 
# Gaussian walk.
#
# ADVANTAGE OVER BROKEN LINKS:
# Because there are no broken links, the translation operator (shifting)
# is completely uniform across the grid. This allows for 100% NumPy
# vectorization, making this script significantly faster to execute
# than the link-breaking method.
# =====================================================================

import numpy as np
from gbm_simulator import compute_normalized_returns
from return_analysis import compute_moments, compute_tail_probabilities

# =====================================================================
# FUNCTIONS 1-4 & 6-7 remain identical to your core logic
# =====================================================================

def initialize_state(n_steps, initial_coin="symmetric"):
    size = 2 * n_steps + 1
    a = np.zeros(size, dtype=complex)
    b = np.zeros(size, dtype=complex)
    center = n_steps

    if initial_coin == "symmetric":
        a[center] = 1.0 / np.sqrt(2)
        b[center] = 1j  / np.sqrt(2)
    elif initial_coin == "up":
        a[center] = 1.0
        b[center] = 0.0
    elif initial_coin == "down":
        a[center] = 0.0
        b[center] = 1.0
    else:
        a0, b0 = initial_coin
        a[center] = a0
        b[center] = b0
    return a, b

def build_coin_matrix(xi, theta, zeta):
    coin = np.array([
        [np.exp(1j*xi)   * np.cos(theta),   np.exp(1j*zeta)  * np.sin(theta)],
        [np.exp(-1j*zeta) * np.sin(theta),  -np.exp(-1j*xi)  * np.cos(theta)]
    ], dtype=complex)
    return coin

def evolve_quantum_walk(n_steps, theta, eta=0.0, initial_coin="symmetric"):
    # Pure unitary walk (no decoherence)
    xi   = eta
    zeta = 0.0
    coin = build_coin_matrix(xi, theta, zeta)
    a, b = initialize_state(n_steps, initial_coin)
    size = len(a)

    for step in range(n_steps):
        after_coin_a = coin[0, 0] * a  +  coin[0, 1] * b
        after_coin_b = coin[1, 0] * a  +  coin[1, 1] * b

        new_a = np.zeros(size, dtype=complex)
        new_b = np.zeros(size, dtype=complex)
        new_a[1:] = after_coin_a[:-1]
        new_b[:-1] = after_coin_b[1:]
        a, b = new_a, new_b

    return np.abs(a)**2 + np.abs(b)**2

def extract_positions_and_probs(prob, n_steps):
    positions = np.arange(-n_steps, n_steps + 1)
    return positions, prob

def sample_returns_from_qw(prob, n_steps, sigma, dt, n_paths, n_samples_per_path, seed=None):
    rng = np.random.default_rng(seed)
    positions = np.arange(-n_steps, n_steps + 1).astype(float)
    prob_norm = prob / prob.sum()
    
    mean_pos = np.sum(positions * prob_norm)
    std_pos  = np.sqrt(np.sum((positions - mean_pos)**2 * prob_norm))
    target_std = sigma * np.sqrt(dt)
    scale = target_std / std_pos if std_pos > 0 else 1.0

    total_samples = n_paths * n_samples_per_path
    sampled_indices = rng.choice(
        len(positions), size=total_samples, replace=True, p=prob_norm
    )
    
    sampled_positions = positions[sampled_indices]
    scaled_returns = sampled_positions * scale
    return scaled_returns.reshape(n_paths, n_samples_per_path)

# =====================================================================
# FUNCTION 5 — evolve_with_phase_decoherence (THE NEW METHOD)
# =====================================================================
#
# This implements Equation (22) from the paper.
# At each time step, with probability p, the parameter ζ (zeta) is 
# drawn from a uniform distribution [0, 2π). 
# Otherwise, ζ = 0.
# =====================================================================

def evolve_with_phase_decoherence(n_steps, theta, p,
                             eta=0.0,
                             initial_coin="symmetric",
                             n_simulations=1000,
                             seed=None):
    
    rng = np.random.default_rng(seed)
    size = 2 * n_steps + 1
    accumulated_prob = np.zeros(size)
    xi = eta  

    for sim in range(n_simulations):
        a, b = initialize_state(n_steps, initial_coin)

        for step in range(n_steps):
            
            # 1. Random Phase Generation (Eq 22)
            # With probability p, we randomize the phase zeta
            # This destroys the coherence of the wave function
            if rng.random() < p:
                zeta = rng.uniform(0, 2 * np.pi)
            else:
                zeta = 0.0

            # 2. Build the coin for THIS specific time step
            coin = build_coin_matrix(xi, theta, zeta)

            # 3. Apply Coin (Vectorized)
            after_coin_a = coin[0, 0] * a  +  coin[0, 1] * b
            after_coin_b = coin[1, 0] * a  +  coin[1, 1] * b

            # 4. Standard Shift (Vectorized - NO BROKEN LINKS)
            # Because we aren't breaking physical links, we don't need
            # the slow 'for j in range(size)' loop. We just slice arrays.
            new_a = np.zeros(size, dtype=complex)
            new_b = np.zeros(size, dtype=complex)
            
            new_a[1:] = after_coin_a[:-1]
            new_b[:-1] = after_coin_b[1:]

            a, b = new_a, new_b

        prob_this_sim  = np.abs(a)**2 + np.abs(b)**2
        accumulated_prob += prob_this_sim

    return accumulated_prob / n_simulations


# =====================================================================
# FUNCTION 8 — simulate_qw_prices (Updated for phase decoherence)
# =====================================================================

def simulate_qw_prices(S0, mu, sigma, n_paths, n_steps_gbm,
                        dt, qw_steps, theta, p=0.0,
                        eta=0.0, initial_coin="symmetric",
                        n_simulations=1000, seed=None):
    
    if p == 0.0:
        prob = evolve_quantum_walk(qw_steps, theta, eta, initial_coin)
    else:
        prob = evolve_with_phase_decoherence(
            qw_steps, theta, p, eta, initial_coin, n_simulations, seed=seed
        )

    qw_returns = sample_returns_from_qw(
        prob, qw_steps, sigma, dt,
        n_paths, n_steps_gbm, seed=seed
    )

    log_price_changes = np.cumsum(qw_returns, axis=1)
    time_grid = np.linspace(dt, n_steps_gbm * dt, n_steps_gbm)
    drift = (mu - 0.5 * sigma**2) * time_grid
    
    log_prices = drift + log_price_changes
    prices_no_s0 = S0 * np.exp(log_prices)
    s0_col = np.full((n_paths, 1), S0)
    prices = np.hstack([s0_col, prices_no_s0])

    return prices


# =====================================================================
# VERIFICATION BLOCK
# =====================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("LAYER 6 — QUANTUM WALK (PHASE DECOHERENCE) TESTS")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Test 1 — full price simulation
    # ------------------------------------------------------------------
    print(f"\nTest 1 — Full quantum walk price simulation (Running FAST)")

    prices = simulate_qw_prices(
        S0          = 100.0,
        mu          = 0.07,
        sigma       = 0.20,
        n_paths     = 10000,       
        n_steps_gbm = 252,
        dt          = 1/252,
        qw_steps    = 500,      # Increased to 500 steps to fully capture the phase decoherence effects
        theta       = np.pi/4,
        p           = 0.1250,        # Phase noise probability (p-tilde)
        initial_coin = "up",       # Asymmetric bubble setting
        n_simulations = 1000,      
        seed        = 42
    )

    print(f"  Shape (expected (10000, 253)) : {prices.shape}")
    print(f"  Mean final price              : ${np.mean(prices[:,-1]):.2f}")

    # ------------------------------------------------------------------
    # Test 2 — Visual tail probabilities vs Gaussian
    # ------------------------------------------------------------------
    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)
    tails     = compute_tail_probabilities(norm_rets, thresholds=[2, 3])

    print(f"\nTest 2 — Extreme events (Fat Tails via Phase Noise)")
    print(f"  QW excess kurtosis   : {moments['kurtosis']:.4f} (Bounded Truncation)")
    print(f"  QW skewness          : {moments['skewness']:.4f}")
    
    print(f"\n  Tail Event Probabilities (QW vs Gaussian baseline):")
    print(f"  > 2 sigma events     : QW={tails[2]['empirical']:.4f} | Gaussian={tails[2]['gaussian']:.4f}")
    print(f"  > 3 sigma events     : QW={tails[3]['empirical']:.4f} | Gaussian={tails[3]['gaussian']:.4f}")

    if tails[2]['empirical'] > tails[2]['gaussian'] or tails[3]['empirical'] > tails[3]['gaussian']:
        print(f"\n  FAT TAILS CONFIRMED — QW generates more extreme events than GBM")
    else:
        print(f"\n  Tail probabilities not elevated. Try tuning p.")

"""     print("=" * 60)
print("SEARCHING BEST p FOR MAX KURTOSIS (PHASE DECOHERENCE)")
print("=" * 60)

# ------------------------------------------------------------
# PARAMETER RANGE (focus where it matters)
# ------------------------------------------------------------
p_values = np.linspace(0.0, 0.6, 25)   # phase decoherence works here

results = []

for p in p_values:
    print(f"\nRunning p = {p:.3f}")

    prices = simulate_qw_prices(
        S0=100.0,
        mu=0.07,
        sigma=0.20,
        n_paths=8000,          # balanced speed vs accuracy
        n_steps_gbm=252,
        dt=1/252,
        qw_steps=300,          # slightly higher for better tails
        theta=np.pi/4,
        p=p,
        n_simulations=1500,
        seed=42
    )

    # --- normalized returns ---
    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)

    kurt = moments['kurtosis']
    skew = moments['skewness']

    results.append({
        "p": p,
        "kurtosis": kurt,
        "skewness": skew
    })

    print(f"  Kurtosis : {kurt:.4f}")
    print(f"  Skewness : {skew:.4f}")

# ------------------------------------------------------------
# FIND BEST p = 0.1250 (or close) for MAX KURTOSIS
# ------------------------------------------------------------
best = max(results, key=lambda x: x['kurtosis'])

print("\n" + "=" * 60)
print("BEST p FOUND")
print("=" * 60)
print(f"p = {best['p']:.4f}")
print(f"kurtosis = {best['kurtosis']:.4f}")
print(f"skewness = {best['skewness']:.4f}")   
 """


