"""
GoalPath model: efficient frontier (SciPy) + Monte Carlo goal simulation (NumPy).

Used by app.py (the Shiny app) and can also be run on its own:
    python goalpath_model.py          -> runs the base case and prints results
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA_FILE = Path(__file__).parent / "data" / "returns.csv"

# The consideration set: 17 ETFs in 5 groups, all with monthly data back to mid-2007
UNIVERSE = {
    "Cash & money market": {"BIL": "1-3 month Treasury bills", "SHV": "Short Treasury bonds (<1 yr)"},
    "Bonds":               {"SHY": "1-3 yr Treasuries", "IEF": "7-10 yr Treasuries", "TLT": "20+ yr Treasuries",
                            "TIP": "Inflation-protected Treasuries", "LQD": "Investment-grade corporate",
                            "HYG": "High-yield corporate", "BND": "Total US bond market"},
    "US stocks":           {"SPY": "S&P 500", "QQQ": "Nasdaq 100 (tech)", "IWM": "US small companies"},
    "International stocks": {"EFA": "Developed markets", "EEM": "Emerging markets"},
    "Real assets":         {"VNQ": "Real estate (REITs)", "GLD": "Gold", "DBC": "Commodities"},
}
ALL_TICKERS = [t for group in UNIVERSE.values() for t in group]
TICKER_NAMES = {t: n for group in UNIVERSE.values() for t, n in group.items()}
CASH = "BIL"
RF = 0.04 / 12                 # risk-free rate for Max Sharpe (4% a year), same as the PoC script
# Real crash windows placed in the final 12 months (same windows as the PoC script)
CRASH_YEARS = {"2008 crash (Mar 2008 - Feb 2009)": ("2008-03", "2009-02"),
               "Covid 2020 (Apr 2019 - Mar 2020)": ("2019-04", "2020-03"),
               "2022 bear (Jan - Dec 2022)": ("2022-01", "2022-12")}


def crash_rows(index, key):
    """Row positions of a crash window in the returns table (12 consecutive months)."""
    a, b = CRASH_YEARS[key]
    months = index.to_period("M")
    rows = np.where((months >= pd.Period(a, "M")) & (months <= pd.Period(b, "M")))[0]
    if len(rows) != 12:
        raise ValueError(f"Data for the {key} window is incomplete.")
    return rows


# ---------------------------------------------------------------------------- data
def load_returns(path=DATA_FILE):
    """Monthly returns (rows = months, columns = tickers), created by build_data.py."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df[[t for t in ALL_TICKERS if t in df.columns]].dropna()


# ---------------------------------------------------------------------------- optimization
def _max_return_weights(mu, cap):
    """Highest-return portfolio under the per-fund cap (fill best funds first)."""
    w = np.zeros(len(mu))
    left = 1.0
    for i in np.argsort(-mu):
        w[i] = min(cap, left)
        left -= w[i]
        if left <= 1e-12:
            break
    return w


def _solve(objective, n, cap, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}] + list(extra)
    best = None
    for start in (np.full(n, 1 / n), np.random.default_rng(0).dirichlet(np.ones(n))):
        start = np.clip(start, 0, cap)
        start = start / start.sum()
        res = minimize(objective, start, method="SLSQP", bounds=[(0, cap)] * n,
                       constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("Optimizer did not converge")
    w = np.clip(best.x, 0, cap)
    return w / w.sum()


def efficient_frontier(mu, cov, cap, points=25):
    """Lowest-risk portfolio for each target return, from minimum risk to maximum return."""
    n = len(mu)
    if cap * n < 1 - 1e-9:
        raise ValueError(f"A {cap:.0%} cap is too low for {n} funds (need at least {1 / n:.0%}).")
    var = lambda w: w @ cov @ w
    w_min = _solve(var, n, cap)
    r_lo, r_hi = w_min @ mu, _max_return_weights(mu, cap) @ mu
    frontier = [w_min]
    for target in np.linspace(r_lo, r_hi, points)[1:]:
        con = {"type": "ineq", "fun": lambda w, t=target: w @ mu - t}
        frontier.append(_solve(var, n, cap, [con]))
    return np.array(frontier)


def max_sharpe(mu, cov, cap, rf):
    n = len(mu)
    neg_sharpe = lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w)
    return _solve(neg_sharpe, n, cap)


# ---------------------------------------------------------------------------- simulation
@dataclass
class Scenario:
    goal: float = 60_000
    years: int = 5
    monthly: float = 800
    start: float = 0
    paths: int = 10_000
    block: int = 1                 # 1 = sample single months; 12 = sample 12-month blocks
    crash: str | None = None       # key of CRASH_YEARS, or None
    glide_to_cash: bool = False    # move gradually into cash (BIL) in the final 12 months
    seed: int = 42


def sample_month_index(n_hist, months, paths, block, seed):
    """Which historical month each simulated month uses (paths x months)."""
    rng = np.random.default_rng(seed)
    n_blocks = -(-months // block)
    starts = rng.integers(0, n_hist - block + 1, size=(paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(paths, -1)
    return idx[:, :months]


def portfolio_paths(R, w, idx, sc: Scenario, crash_rows=None):
    """Monthly portfolio returns along each simulated path (paths x months)."""
    port_hist = R @ w
    r = port_hist[idx].copy()
    if crash_rows is not None:                       # real crash year in the final 12 months
        r[:, -12:] = port_hist[crash_rows][None, :]
    if sc.glide_to_cash and CASH_COL is not None:
        cash_hist = R[:, CASH_COL]
        cash = cash_hist[idx].copy()
        if crash_rows is not None:
            cash[:, -12:] = cash_hist[crash_rows][None, :]
        share = np.arange(1, 13) / 12                # 1/12 ... 12/12 in cash over the final year
        r[:, -12:] = (1 - share) * r[:, -12:] + share * cash[:, -12:]
    return r


CASH_COL = None  # set by run_plan to the column index of BIL (if included)


def growth_factors(r):
    """Final wealth = start * G + monthly * A for every path (contribution at the start of each month)."""
    growth = 1 + r
    G = growth.prod(axis=1)
    A = np.flip(np.cumprod(np.flip(growth, axis=1), axis=1), axis=1).sum(axis=1)
    return G, A


def summarize(G, A, sc: Scenario, confidence=0.80):
    final = sc.start * G + sc.monthly * A
    needed_each = np.maximum(0, (sc.goal - sc.start * G) / A)      # contribution each path needs
    short = sc.goal - final[final < sc.goal]
    return {
        "p_goal": float((final >= sc.goal).mean()),
        "median": float(np.median(final)),
        "bad_case": float(np.percentile(final, 5)),
        "needed_80": float(np.percentile(needed_each, confidence * 100)),
        "median_shortfall": float(np.median(short)) if len(short) else 0.0,
        "_needed_each": needed_each,
    }


def wealth_bands(r, sc: Scenario):
    """5/25/50/75/95th percentile balance at each month, for the fan chart."""
    w = np.full(r.shape[0], float(sc.start))
    out = []
    for t in range(r.shape[1]):
        w = (w + sc.monthly) * (1 + r[:, t])
        out.append(np.percentile(w, [5, 25, 50, 75, 95]))
    return np.array(out)


# ---------------------------------------------------------------------------- full plan
@dataclass
class PlanResult:
    tickers: list
    weights: dict                      # objective name -> weight vector
    stats: dict                        # portfolio name -> summary dict
    chosen: str
    bands: np.ndarray
    contribution_curve: pd.DataFrame
    stress: pd.DataFrame
    data_months: int
    data_start: str
    data_end: str
    frontier_size: int
    notes: list = field(default_factory=list)


def run_plan(returns: pd.DataFrame, tickers, sc: Scenario, cap=0.25, objective="Highest chance of reaching goal"):
    global CASH_COL
    tickers = [t for t in tickers if t in returns.columns]
    if len(tickers) < 2:
        raise ValueError("Pick at least two funds.")
    sub = returns[tickers]
    R = sub.to_numpy()
    CASH_COL = tickers.index(CASH) if CASH in tickers else None
    notes = []
    if sc.glide_to_cash and CASH_COL is None:
        notes.append("Move-to-cash needs BIL in the fund list, so it was skipped.")

    mu, cov = R.mean(axis=0), np.cov(R, rowvar=False, ddof=0)    # population covariance (as in Problem 2)
    rf = RF
    frontier = efficient_frontier(mu, cov, cap)
    w_sharpe = max_sharpe(mu, cov, cap, rf)

    months = sc.years * 12
    idx = sample_month_index(len(R), months, sc.paths, sc.block, sc.seed)
    crash = crash_rows(sub.index, sc.crash) if sc.crash else None

    def stats_for(w):
        G, A = growth_factors(portfolio_paths(R, w, idx, sc, crash))
        return summarize(G, A, sc)

    # Highest chance of reaching the goal: walk the efficient frontier and keep the best;
    # ties (P(goal) equal to 0.1 point) go to the better bad case - same rule as the PoC script.
    candidates = list(frontier) + [w_sharpe]
    cand_stats = [stats_for(w) for w in candidates]
    i_best = max(range(len(frontier)),
                 key=lambda i: (round(cand_stats[i]["p_goal"], 3), cand_stats[i]["bad_case"]))

    weights = {
        "Highest chance of reaching goal": candidates[i_best],
        "Max Sharpe ratio": w_sharpe,
        "Minimum risk": frontier[0],
    }
    stats = {
        "Highest chance of reaching goal": cand_stats[i_best],
        "Max Sharpe ratio": cand_stats[-1],
        "Minimum risk": cand_stats[0],
    }

    # Simple benchmarks (built from the full data set so they are always available)
    full = returns.to_numpy()
    cols = list(returns.columns)
    def bench(spec):
        w = np.zeros(len(cols))
        for t, share in spec.items():
            w[cols.index(t)] = share
        return w
    saved = CASH_COL
    CASH_COL = cols.index(CASH) if CASH in cols else None
    for name, spec in {f"Equal weight (all {len(cols)})": {t: 1 / len(cols) for t in cols},
                       "60/40 stocks/bonds": {"SPY": 0.6, "BND": 0.4},
                       "100% S&P 500": {"SPY": 1.0}}.items():
        if all(t in cols for t in spec):
            crash_full = crash_rows(returns.index, sc.crash) if sc.crash else None
            G, A = growth_factors(portfolio_paths(full, bench(spec), idx, sc, crash_full))
            stats[name] = summarize(G, A, sc)
    CASH_COL = saved

    chosen_w = weights[objective]
    r_chosen = portfolio_paths(R, chosen_w, idx, sc, crash)
    bands = wealth_bands(r_chosen, sc)

    needed = stats[objective]["_needed_each"]
    amounts = np.arange(max(100, round(sc.monthly * 0.5, -1)), round(sc.monthly * 1.6, -1) + 1, 10)
    curve = pd.DataFrame({"monthly": amounts, "p_goal": [(needed <= a).mean() for a in amounts]})

    # Stress test: the chosen mix with each real crash in the final year
    rows = []
    for label in ["Normal markets"] + list(CRASH_YEARS):
        cr = crash_rows(sub.index, label) if label in CRASH_YEARS else None
        G, A = growth_factors(portfolio_paths(R, chosen_w, idx, sc, cr))
        s = summarize(G, A, sc)
        rows.append({"Scenario": label, "Chance of reaching goal": s["p_goal"],
                     "Median balance": s["median"]})
    stress = pd.DataFrame(rows)

    return PlanResult(tickers=tickers, weights=weights, stats=stats, chosen=objective, bands=bands,
                      contribution_curve=curve, stress=stress, data_months=len(R),
                      data_start=sub.index[0].strftime("%b %Y"), data_end=sub.index[-1].strftime("%b %Y"),
                      frontier_size=len(frontier), notes=notes)


if __name__ == "__main__":
    rets = load_returns()
    res = run_plan(rets, ALL_TICKERS, Scenario())
    print(f"Data: {res.data_months} months, {res.data_start}-{res.data_end}, {len(res.tickers)} funds")
    for name, s in res.stats.items():
        print(f"{name:34s} P(goal) {s['p_goal']:6.1%}  median ${s['median']:>9,.0f}  "
              f"bad case ${s['bad_case']:>9,.0f}  needed for 80% ${s['needed_80']:,.0f}/mo")
    w = res.weights[res.chosen]
    print("Recommended mix:", {t: f"{x:.0%}" for t, x in zip(res.tickers, w) if x > 0.005})
    print(res.stress.to_string(index=False))
