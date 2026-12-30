# GoalPath – Goal-Based Investing for New Grads

**Live app:** https://achung03-goalpath-app.share.connect.posit.cloud

MGT 4170 Decision Analytics & AI, Villanova School of Business · Fall 2026
Team: Alena Chung, Nhi Bui, Drew Pollock

![GoalPath app](images/app.jpg)

## The question

Most planning tools ask "how much risk can you take?" A new grad saving for a goal really wants to know:
**"What's my chance of having $60,000 by my deadline, and what should I do to improve it?"**

## What GoalPath does

Enter a goal, timeline, monthly contribution and starting balance. GoalPath returns:

- A recommended mix across 17 ETFs (cash, bonds, US and international stocks, real assets)
- The chance of reaching the goal, plus typical and bad-case (5th percentile) balances
- The monthly amount needed for 80% confidence
- A stress test that puts a real crash (2008, Covid 2020 or 2022) in the final year
- A plain-English AI summary that is checked against the model's numbers

## Key results (base case: $60K in 5 years at $800/month)

| Strategy | Chance of reaching goal | Median balance |
|---|---|---|
| **GoalPath (ours)** | **62.9%** | **$64,189** |
| Max Sharpe | 59.8% | $62,092 |
| 100% S&P 500 | 58.5% | $62,949 |
| 60/40 stocks/bonds | 42.6% | $58,488 |
| Equal weight | 23.4% | $55,437 |
| Minimum risk | 0.0% | $50,490 |

- $884/month is needed for 80% confidence
- Moving into cash in the final year raises the 2008-crash scenario from 0.3% to 19.9%
- The "safest" portfolio was the least likely to reach a 5-year goal

## How it works

1. **Data:** 234 months (Jun 2007 – Nov 2026) of Yahoo Finance prices for 17 ETFs, with API retries and a CSV backup
2. **Optimization:** SciPy SLSQP efficient frontier (no shorting, 25% max per fund)
3. **Simulation:** 10,000 five-year futures, bootstrapping whole historical months so funds move together as they really did
4. **Recommendation:** the frontier portfolio with the highest goal probability, plus the monthly amount needed for 80% confidence
5. **AI summary:** LangChain + gpt-5-mini sees only computed results, and an automatic number check flags any figure that doesn't match the model

## Validation

- Hand calculations match ($48,000 at 0% return, $60,007 at 8.86% a year)
- Results stay stable across random seeds (63.0–64.2%)
- Every optimizer run converged
- The plan hit the goal in 85% of 175 real five-year periods since 2007

## Screenshots

**Recommended mix and range of outcomes**
![Mix and fan chart](images/mix_and_fan_chart.jpg)

**How the monthly amount changes your chances, compared with other strategies**
![Contribution curve and comparison](images/contribution_curve.jpg)

**Stress test: a real crash in the final year**
![Stress test](images/stress_test.jpg)

## Analysis script output

**Verification checks**
![Verification output](images/output_verification.jpg)

**AI summary: the model's numbers go in, and every number in the summary is checked against them**
![AI summary output](images/output_ai_input.jpg)

<details>
<summary>More output: data load, results and stress test</summary>

![Data output](images/output_data.jpg)

![Results output](images/output_results.jpg)

![Stress test output](images/output_stress_test.jpg)

</details>

## Repo structure

```
app.py                         Shiny for Python app
goalpath_model.py              optimizer, simulation and stress test (used by the app)
build_data.py                  downloads ETF prices from Yahoo Finance to data/returns.csv
data/returns.csv               cached monthly returns, so the app runs without the API
analysis/goalpath_analysis.py  original end-to-end analysis script with verification checks
requirements.txt
```

## Run it locally

```bash
pip install -r requirements.txt
python goalpath_model.py      # prints the base-case results
shiny run app.py              # opens the app
python build_data.py          # optional: refresh data/returns.csv with the latest prices
```

The AI summary needs an `OPENAI_API_KEY` in a `.env` file or environment variable. Everything else runs without it.

## Tech

Python (pandas, NumPy, SciPy, matplotlib), yahooquery, LangChain, OpenAI gpt-5-mini, Shiny for Python, Posit Connect Cloud

## My role

I led the Python prototype, using Claude as a coding assistant to build the first version of the optimizer, Monte Carlo simulation and AI summary. Alena then built the Shiny app on top of that code. For our final presentation, I built the foundation of the deck and covered verification, risk handling and how the results are measured.

---
*Educational project based on market history since 2007. Past returns may not repeat. Not financial advice.*
