"""
MGT 4170 - Group 4 - Final Project: GoalPath (original analysis script)
Goal-based investing planner for a new grad.
  1. Data: adjusted monthly closes from yahooquery (cached to CSV)
  2. Optimization: SciPy SLSQP efficient frontier, Min Risk and Max Sharpe portfolios
  3. Simulation: NumPy bootstrapped Monte Carlo, pick the frontier portfolio with the highest P(goal)
  4. Stress test: a real crash (2008, Covid 2020, 2022) in the final year before the deadline
  5. Verification checks + fan chart (saved as fan_chart.png)
  6. GenAI: LangChain + gpt-5-mini turns the results into a plain-English summary, then a number check
Run:  python analysis/goalpath_analysis.py
"""
import os
import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts as PNG files (no pop-up windows)
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from yahooquery import Ticker

pd.set_option("display.width", 200)

# ---------- Settings: our one real test case ----------
ETFS = ["BIL", "SHV",                                        # cash / money market
        "SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "BND",     # bonds
        "SPY", "QQQ", "IWM", "EFA", "EEM",                   # stocks
        "VNQ", "GLD", "DBC"]                                 # real assets
GOAL, YEARS, C, START = 60_000, 5, 800, 0      # $60K goal, 5 years, $800/month, $0 to start
N_PATHS, MAX_W, RF = 10_000, 0.25, 0.04 / 12   # 25% max per fund  
CACHE = Path("etf_returns_cache.csv")
ENV_PATH = Path(".env")


# ========== 1. DATA ==========
def get_monthly_returns(tickers, retries=3):
    """Adjusted monthly closes -> monthly returns. Falls back to the CSV cache if Yahoo is down."""
    for attempt in range(1, retries + 1):
        try:
            hist = Ticker(tickers).history(period="max", interval="1mo")
            if isinstance(hist, pd.DataFrame) and not hist.empty:
                break
        except Exception as e:
            print(f"Yahoo attempt {attempt} failed: {e}")
        time.sleep(3 * attempt)
    else:
        print("Yahoo unavailable, loading cached returns instead")
        cached = pd.read_csv(CACHE, index_col=0)
        cached.index = pd.PeriodIndex(cached.index, freq="M")
        return cached

    df = hist.reset_index()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    df["month"] = df["date"].dt.to_period("M")
    prices = df.sort_values("date").groupby(["month", "symbol"])["adjclose"].last().unstack("symbol")[tickers]
    print("First month of data per fund:")
    print(prices.apply(lambda s: s.first_valid_index()).sort_values())
    returns = prices.pct_change(fill_method=None).dropna()   # keep only months where every ETF has data
    if returns.index[-1] == pd.Period.now("M"):
        returns = returns.iloc[:-1]                          # drop the current, unfinished month
    returns.to_csv(CACHE)
    return returns


returns = get_monthly_returns(ETFS)
print("=== 1. DATA ===")
print(f"{len(returns)} months x {returns.shape[1]} ETFs ({returns.index[0]} to {returns.index[-1]}), "
      f"missing values: {returns.isna().sum().sum()}")
print(returns.head().round(4))


# ========== 2. OPTIMIZATION + SIMULATION ==========
R = returns.to_numpy()
mu = R.mean(axis=0)
cov = np.cov(R, rowvar=False, ddof=0)       # population covariance, same as Problem 2
n = len(ETFS)
w0 = np.ones(n) / n


def vol(w):
    return np.sqrt(w @ cov @ w)


def solve(objective, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(objective, w0, method="SLSQP", bounds=[(0, MAX_W)] * n, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    assert res.success, res.message
    return res.x


# every portfolio gets the SAME random historical months, so the comparison is fair
IDX = np.random.default_rng(42).integers(0, len(R), size=(N_PATHS, YEARS * 12))


def grow(port_r, C=C, start=START, keep_path=False):
    """Wealth over time: W(t+1) = (W(t) + C) x (1 + r(t)). One row per path."""
    W = np.full(port_r.shape[0], start, dtype=float)
    path = []
    for t in range(port_r.shape[1]):
        W = (W + C) * (1 + port_r[:, t])
        path.append(W.copy())
    return np.array(path).T if keep_path else W


def simulate(w, C=C, idx=IDX):
    return grow(R[idx] @ w, C)


def stats(W):
    return {"P(goal)": (W >= GOAL).mean(), "Median": np.median(W), "5th pct": np.percentile(W, 5)}


spy, bnd = ETFS.index("SPY"), ETFS.index("BND")
sixty40 = np.zeros(n)
sixty40[spy], sixty40[bnd] = 0.6, 0.4
portfolios = {
    "Equal weight": w0,
    "100% SPY": np.eye(n)[spy],
    "60/40 (SPY/BND)": sixty40,
    "Min risk": solve(vol),
    "Max Sharpe": solve(lambda w: -(w @ mu - RF) / vol(w)),
}

# Max P(goal): walk along the efficient frontier, simulate each portfolio, keep the best one
lo, hi = mu @ portfolios["Min risk"], mu @ solve(lambda w: -(w @ mu))
frontier = [solve(vol, [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}]) for t in np.linspace(lo, hi, 25)]
scores = [stats(simulate(w)) for w in frontier]
best = max(range(len(frontier)), key=lambda i: (round(scores[i]["P(goal)"], 3), scores[i]["5th pct"]))
best_w = frontier[best]
portfolios["Max P(goal) (ours)"] = best_w

table = pd.DataFrame({name: stats(simulate(w)) for name, w in portfolios.items()}).T
fmt = {"P(goal)": "{:.1%}".format, "Median": "${:,.0f}".format, "5th pct": "${:,.0f}".format}
print(f"\n=== 2. RESULTS: ${C}/month, {YEARS} years, ${GOAL:,} goal, {N_PATHS:,} bootstrapped paths ===")
print(table.apply(lambda col: col.map(fmt[col.name])))
print("\nWeights:")
print(pd.DataFrame(portfolios, index=ETFS).T.round(2))

# smallest monthly contribution that gives 80% confidence (bisection search)
lo_c, hi_c = 0, 3000
for _ in range(30):
    mid = (lo_c + hi_c) / 2
    lo_c, hi_c = (mid, hi_c) if (simulate(best_w, C=mid) >= GOAL).mean() < 0.80 else (lo_c, mid)
print(f"\nMinimum monthly contribution for 80% confidence: ${hi_c:,.0f}")


# ========== 3. BEAR-MARKET STRESS TEST ==========
# first 4 years = normal bootstrapped months, LAST 12 months = a real crash right before the deadline
crises = {"2008 crash": ("2008-03", "2009-02"),
          "Covid 2020": ("2019-04", "2020-03"),
          "2022 bear": ("2022-01", "2022-12")}
rows = {}
for crisis, (a, b) in crises.items():
    crash = returns.loc[a:b].to_numpy()
    for name, w in portfolios.items():
        stressed = np.hstack([R[IDX[:, :48]] @ w, np.tile(crash @ w, (N_PATHS, 1))])
        rows[(name, crisis)] = (grow(stressed) >= GOAL).mean()
stress = pd.Series(rows).unstack()[list(crises)]
print("\n=== 3. STRESS TEST: P(goal) when a real crash hits in the final year ===")
print(stress.loc[list(portfolios)].map("{:.1%}".format))


# ========== 4. VERIFICATION ==========
print("\n=== 4. VERIFICATION ===")
print("Check 1 - hand calc, 0% return:      ", f"${grow(np.zeros((1, 60)))[0]:,.0f}  (expected $48,000)")
print("Check 2 - hand calc, 8.86%/yr steady:",
      f"${grow(np.full((1, 60), 1.0886 ** (1 / 12) - 1))[0]:,.0f}  (expected ~$60,000)")
seeds = [(simulate(best_w, idx=np.random.default_rng(s).integers(0, len(R), (N_PATHS, 60))) >= GOAL).mean()
         for s in range(5)]
print("Check 3 - P(goal) with 5 different seeds:", [f"{p:.1%}" for p in seeds])
print("Check 4 - P(goal) at $600 / $800 / $1,000:",
      [f"{(simulate(best_w, C=c) >= GOAL).mean():.1%}" for c in (600, 800, 1000)])
print("Check 5 - optimizer converged for every portfolio (res.success = True)")
hits = [grow((R[i:i + 60] @ best_w)[None, :])[0] >= GOAL for i in range(len(R) - 59)]
print(f"Check 6 - real history: hit the goal in {np.mean(hits):.0%} of {len(hits)} actual 5-year windows")

paths = grow(R[IDX] @ best_w, keep_path=True)
x = np.arange(1, YEARS * 12 + 1)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.fill_between(x, *np.percentile(paths, [5, 95], axis=0), alpha=0.2, label="5th-95th percentile")
ax.fill_between(x, *np.percentile(paths, [25, 75], axis=0), alpha=0.4, label="25th-75th percentile")
ax.plot(x, np.median(paths, axis=0), label="Median")
ax.axhline(GOAL, ls="--", color="k", label=f"Goal ${GOAL:,}")
ax.set(xlabel="Month", ylabel="Portfolio value ($)", title="Max P(goal) portfolio: 10,000 simulated paths")
ax.legend()
plt.tight_layout()
plt.savefig("fan_chart.png", dpi=150)
print("Fan chart saved to fan_chart.png")


# ========== 5. GenAI SUMMARY (LangChain + gpt-5-mini) ==========
s = table.loc["Max P(goal) (ours)"]
facts = {"goal": GOAL, "years": YEARS, "monthly_contribution": C, "confidence_target_pct": 80,
         "chance_of_reaching_goal_pct": round(s["P(goal)"] * 100, 1),
         "median_final_value": round(s["Median"]),
         "bad_case_5th_pct": round(s["5th pct"]),
         "monthly_needed_for_80pct": round(hi_c),
         "allocation_pct": {t: round(v * 100) for t, v in zip(ETFS, best_w) if v > 0.005},
         "stress_test_year": 2008,
         "chance_if_2008_crash_in_final_year_pct": round(stress.loc["Max P(goal) (ours)", "2008 crash"] * 100, 1)}

TEMPLATE = """You explain investment planning results to a recent college grad.
Use ONLY the numbers in the JSON below. Do not create, estimate, or re-round any numbers.
Write dollar amounts in full (like $60,000). Do not predict the market or suggest other investments.
Write 4 short, friendly sentences.

Results JSON:
{facts}"""

print("\n=== 5. GenAI SUMMARY ===")
print("INPUT TO LLM:\n" + json.dumps(facts, indent=2))

from dotenv import load_dotenv
load_dotenv(dotenv_path=ENV_PATH, override=True)
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print(f"\nOPENAI_API_KEY not found in {ENV_PATH}, skipping the LLM step")
else:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    model = ChatOpenAI(model="gpt-5-mini", api_key=api_key)   # no temperature: gpt-5-mini doesn't support it
    chain = PromptTemplate(input_variables=["facts"], template=TEMPLATE) | model | StrOutputParser()
    summary = chain.invoke({"facts": json.dumps(facts, indent=2)})
    print("\nLLM OUTPUT:\n" + summary)

    # automatic check: every number in the summary must come from our model
    def flatten(d):
        for v in d.values():
            yield from (flatten(v) if isinstance(v, dict) else [float(v)])

    allowed = set(flatten(facts))
    found = [float(num.replace(",", "")) for num in re.findall(r"\d[\d,]*\.?\d*", summary)]
    bad = [num for num in found if num not in allowed]
    print("\nNumber check:", "PASS - every number came from our model" if not bad
          else f"FLAGGED - not from our model: {bad}")