# quant-simulations

Three quantitative finance simulations written from scratch in NumPy, each rendered as an animation.

| Monte Carlo option pricing | Moving-average crossover | Rolling correlation regimes |
| :---: | :---: | :---: |
| ![Monte Carlo paths](docs/media/monte-carlo.gif) | ![Crossover backtest](docs/media/backtest.gif) | ![Rolling correlation](docs/media/correlation.gif) |

All data here is simulated. Nothing in this repository is market data, and it is for learning, not investment advice.

## The simulations

### Monte Carlo option pricing (`monte-carlo`)

Prices a European call by simulating 100,000 risk-neutral geometric Brownian motion paths

$$S_{t+\Delta t} = S_t \exp\left(\left(r - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right), \qquad Z \sim \mathcal{N}(0, 1)$$

and taking the discounted mean payoff $e^{-rT}\,\mathbb{E}[\max(S_T - K, 0)]$. Two variance-reduction tricks tighten the estimate: antithetic variates (every shock $Z$ is paired with $-Z$) and a control variate on the discounted terminal price, whose expectation is exactly $S_0$. The result is checked against the closed-form Black-Scholes price, and the animation shows the paths fanning out with their 95% band and the terminal distribution.

### Moving-average crossover (`backtest`)

A long/flat strategy on hourly bars: hold the asset while the 9-bar simple moving average is above the 21-bar one. The position is entered on the bar after the signal, so there is no look-ahead, and every change of position pays a proportional fee. The bars come from a regime-switching random walk,

$$\log\frac{C_t}{C_{t-1}} = \mu\, s_t + \sigma Z_t, \qquad s_t \in \{-1, +1\}\ \text{flipping every 50 bars},$$

and the ticker is `SYNTH` to make clear it is simulated. The chart scrolls through the run with entries, exits, equity and the annualised Sharpe ratio $\sqrt{N}\,\bar{r}/s_r$.

### Rolling correlation regimes (`correlation`)

Twelve synthetic assets `SYN01` to `SYN12` driven by a three-factor model

$$r_t = L_t^\top f_t + \varepsilon_t, \qquad f_t \sim \mathcal{N}(0, I),$$

where the loadings $L_t$ are redrawn every 250 days. A 120-day window slides across the history and the heatmap shows the correlation matrix reorganising at each regime change, along with the average pairwise correlation and the share of variance explained by the first principal component, $\lambda_1 / \sum_i \lambda_i$.

## Quickstart

Needs Python 3.10 or newer.

```bash
uv venv && uv pip install -e ".[dev]"
python -m quantsims list
python -m quantsims render all            # full-size mp4s in media/
python -m quantsims render backtest --out renders
```

Run the tests and linter:

```bash
pytest --cov=quantsims
ruff check .
```

The numerics can be used on their own:

```python
from quantsims.option_pricing import Market, black_scholes_call, mc_call, simulate_gbm

market = Market(S0=100, K=105, r=0.05, sigma=0.29, T=1)
estimate = mc_call(market, simulate_gbm(market, n_paths=100_000))
print(estimate.price, estimate.confidence_interval(), black_scholes_call(market))
```

## Layout

```
src/quantsims/
  option_pricing.py   GBM paths, Black-Scholes, Monte Carlo estimator
  backtest.py         synthetic bars and the crossover backtest
  correlation.py      factor-model returns and rolling correlation statistics
  animate/            one matplotlib animation per simulation
  registry.py         the simulations the CLI knows about
  render.py           mp4 output through imageio-ffmpeg
  __main__.py         command line
tests/                unit tests for the numerics and the CLI
```

The simulation modules are pure functions that return new arrays and frames; the animation modules only draw them.

## License

MIT. See [LICENSE](LICENSE).
