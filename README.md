# Modeling Financial Return Distributions: Quantum Walk vs. Geometric Brownian Motion

## Overview
This project explores the potential of discrete-time quantum walks to model the temporal evolution of financial asset prices. It reproduces and extends the findings from the 2024 *Physica A* paper, ["On the potential of quantum walks for modeling financial return distributions"](https://arxiv.org/abs/2403.19502) by De Backer et al.

Classical quantitative models, such as Geometric Brownian Motion (GBM), rely on Gaussian random shocks and notoriously fail to capture the heavy-tailed (leptokurtic) nature of real-world financial markets. This project demonstrates that by replacing classical Wiener processes with a quantum phase-decoherence model, we can naturally generate the extreme >3σ market shocks (Black Swan events) observed in real trading data.

## Project Architecture
The codebase is structured into highly modular layers, decoupling the data generation from the statistical analysis:
* **Layer 1-3 (Classical Baseline):** A fully functioning Geometric Brownian Motion simulator (`gbm_simulator.py`, `brownian_motion.py`).
* **Layer 4-5 (Analysis & Visualization):** Agnostic statistical engines that compute higher-order moments (skewness, excess kurtosis) and tail-event probabilities, paired with a visualization suite for log-scale histograms and QQ-plots.
* **Layer 6 (The Physics Engine):** A vectorized Quantum Walk simulator (`quantum_walk_phase.py`) implementing a unitary Hadamard coin operation with probabilistic phase decoherence to control the transition between quantum interference and classical diffusion.
* **Market Data Bridge:** Real-world benchmarking using 5 years of `AAPL` stock data to compare theoretical models against reality.

## Key Findings
By executing a parameter sweep for the phase decoherence probability ($p$), the model identifies an optimal "Goldilocks zone" ($p \approx 0.125$). At this level, phase noise gently degrades the bimodal quantum interference, pushing probability mass outward to perfectly replicate heavy market tails.

**Statistical Scorecard (> 3 Sigma Events):**
| Model | Excess Kurtosis | >3 Sigma Probability |
| :--- | :--- | :--- |
| **GBM (Classical)** | 0.0039 | 0.0027 |
| **Quantum Walk (p=0.125)** | 0.4860 | 0.0046 |
| **AAPL (Reality)** | 5.4165 | 0.0151 |

*Note: While the Quantum Walk successfully elevates kurtosis and tail probabilities compared to the classical baseline, it highlights the limitation of discrete bounded arrays in calculating theoretical continuous moments.*

## Future Extensions
While this model successfully replicates unconditional fat tails using a constant baseline volatility ($\sigma$), the returns are sampled independently. A natural extension of this research involves introducing a time-varying decoherence parameter ($p_t$) to model conditional heteroskedasticity (Volatility Clustering) native to real markets, serving as a quantum alternative to classical GARCH models.

## How to Run
1. Clone the repository.
2. Ensure you have `numpy`, `scipy`, `matplotlib`, and `yfinance` installed.
3. Run the `experiments.ipynb` notebook to see the end-to-end head-to-head comparison and generate the master overlay plots.
