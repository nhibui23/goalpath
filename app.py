"""
GoalPath - goal-based investing for new grads (Shiny for Python)

Run locally:   shiny run app.py
Data:          data/returns.csv (create/refresh it with build_data.py)
AI summary:    needs OPENAI_API_KEY (environment variable, or a .env file)
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

from goalpath_model import (CRASH_YEARS, TICKER_NAMES, UNIVERSE, Scenario, load_returns, run_plan)

BLUE, BLUE_LIGHT, BLUE_PALE = "#257de0", "#9cc3f0", "#d6e6f9"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OBJECTIVES = ["Highest chance of reaching goal", "Max Sharpe ratio", "Minimum risk"]

RETURNS = load_returns()
DATA_LABEL = (f"{RETURNS.shape[1]} funds, {len(RETURNS)} months of real returns "
              f"({RETURNS.index[0]:%b %Y} – {RETURNS.index[-1]:%b %Y}), incl. 2008, 2020 and 2022")


def money(x):
    return f"${x:,.0f}"


def new_ax(w=6.4, h=3.6):
    """A figure drawn at a fixed size; it is saved as a PNG that scales to the card width."""
    fig, ax = plt.subplots(figsize=(w, h), dpi=150, layout="constrained")
    return fig, ax


def as_image(fig):
    """Save the chart to a temporary PNG for render.image (keeps text proportional)."""
    import tempfile
    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(f.name, dpi=150)
    plt.close(fig)
    return {"src": f.name, "width": "100%", "style": "height:auto;"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------- UI
fund_inputs = [
    ui.input_checkbox_group(f"funds_{i}", group,
                            {t: f"{t} – {name}" for t, name in funds.items()},
                            selected=list(funds))
    for i, (group, funds) in enumerate(UNIVERSE.items())
]

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("Your goal"),
        ui.input_numeric("goal", "Goal amount ($)", 60_000, min=1_000, step=1_000),
        ui.input_slider("years", "Years until you need it", 1, 10, 5),
        ui.input_numeric("monthly", "Monthly investment ($)", 800, min=0, step=50),
        ui.input_numeric("start", "Starting balance ($)", 0, min=0, step=500),
        ui.input_select("objective", "What should we optimize?", OBJECTIVES),
        ui.input_action_button("run", "Run my plan", class_="btn-primary w-100"),
        ui.accordion(
            ui.accordion_panel(
                "Advanced options",
                ui.input_slider("cap", "Max share in any one fund", 10, 100, 25, step=5, post="%"),
                ui.input_select("crash", "Stress test: real crash in the final year",
                                {"": "None (normal markets)", **{k: k for k in CRASH_YEARS}}),
                ui.input_checkbox("glide", "Move gradually into cash (BIL) during the final year", False),
                ui.input_radio_buttons("block", "How futures are built",
                                       {"1": "Random single months", "12": "Random 12-month stretches"},
                                       selected="1"),
            ),
            ui.accordion_panel("Funds the optimizer may use", *fund_inputs),
            open=False,
        ),
        width=330,
    ),
    ui.h3("GoalPath: will your plan reach your goal?"),
    ui.p(f"Data: {DATA_LABEL}. 10,000 simulated futures built from real historical months.",
         class_="text-muted small"),
    ui.output_ui("notes"),
    ui.layout_columns(
        ui.value_box("Chance of reaching your goal", ui.output_text("vb_p")),
        ui.value_box("Monthly amount for 80% confidence", ui.output_text("vb_need")),
        ui.value_box("Typical ending balance", ui.output_text("vb_median")),
        ui.value_box("Bad case (only 5% end lower)", ui.output_text("vb_bad")),
        fill=False,
    ),
    ui.layout_columns(
        ui.card(ui.card_header("Recommended investment mix"), ui.output_image("mix_plot", height="auto")),
        ui.card(ui.card_header("Range of possible balances over time"), ui.output_image("fan_plot", height="auto")),
        col_widths=[5, 7],
    ),
    ui.layout_columns(
        ui.card(ui.card_header("How your monthly amount changes your chances"),
                ui.output_image("curve_plot", height="auto")),
        ui.card(ui.card_header("Compare with other strategies"), ui.output_ui("compare_table")),
        col_widths=[6, 6],
    ),
    ui.card(ui.card_header("Stress test: what if a real crash hits in your final year?"),
            ui.output_ui("stress_table")),
    ui.card(
        ui.card_header("Plain-English summary (AI-generated)"),
        ui.input_action_button("ai", "Write my summary", class_="btn-outline-primary"),
        ui.output_ui("ai_summary"),
    ),
    ui.p("Educational tool based on market history since 2007. Past returns may not repeat. "
         "Not financial advice. Ignores taxes, fund fees and inflation.", class_="text-muted small"),
    title="GoalPath",
)


# ---------------------------------------------------------------------------- server
def server(input, output, session):

    @reactive.calc
    @reactive.event(input.run, ignore_none=False)
    def plan():
        tickers = [t for i in range(len(UNIVERSE)) for t in input[f"funds_{i}"]()]
        sc = Scenario(goal=input.goal() or 0, years=input.years(), monthly=input.monthly() or 0,
                      start=input.start() or 0, block=int(input.block()),
                      crash=input.crash() or None, glide_to_cash=input.glide())
        if sc.goal <= 0:
            return {"error": "Please enter a goal amount above $0."}
        with ui.Progress(min=0, max=1) as p:
            p.set(0.3, message="Optimizing and simulating 10,000 futures…")
            try:
                res = run_plan(RETURNS, tickers, sc, cap=input.cap() / 100, objective=input.objective())
            except Exception as e:
                return {"error": str(e)}
        return {"res": res, "sc": sc}

    def ok():
        r = plan()
        return None if "error" in r else r

    def chosen_stats():
        r = ok()
        return r["res"].stats[r["res"].chosen] if r else None

    @render.ui
    def notes():
        r = plan()
        if "error" in r:
            return ui.div("⚠️ " + r["error"], class_="alert alert-warning")
        msgs = list(r["res"].notes)
        s = chosen_stats()
        if s and s["p_goal"] < 1 and s["median_shortfall"] > 0:
            msgs.append(f"When this plan misses the goal, it is typically short by {money(s['median_shortfall'])}.")
        if r["sc"].crash:
            msgs.append(f"Stress test on: the {r['sc'].crash} is placed in your final year.")
        return ui.div(*[ui.div(m) for m in msgs], class_="alert alert-light small") if msgs else None

    @render.text
    def vb_p():
        s = chosen_stats()
        return f"{s['p_goal']:.1%}" if s else "–"

    @render.text
    def vb_need():
        s = chosen_stats()
        return f"{money(s['needed_80'])}/mo" if s else "–"

    @render.text
    def vb_median():
        s = chosen_stats()
        return money(s["median"]) if s else "–"

    @render.text
    def vb_bad():
        s = chosen_stats()
        return money(s["bad_case"]) if s else "–"

    @render.image(delete_file=True)
    def mix_plot():
        r = ok()
        if not r:
            return None
        res = r["res"]
        w = pd.Series(res.weights[res.chosen], index=res.tickers)
        w = w[w > 0.005].sort_values()
        fig, ax = new_ax(4.4, 0.7 + 0.38 * max(len(w), 3))
        ax.barh([f"{t}  {TICKER_NAMES[t]}" for t in w.index], w.values, color=BLUE, height=0.6)
        for i, v in enumerate(w.values):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=INK, fontsize=10)
        ax.set_xlim(0, max(w.max() * 1.25, 0.1))
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        return as_image(fig)

    @render.image(delete_file=True)
    def fan_plot():
        r = ok()
        if not r:
            return None
        b, sc = r["res"].bands, r["sc"]
        m = np.arange(1, len(b) + 1)
        fig, ax = new_ax(5.6, 3.3)
        ax.fill_between(m, b[:, 0], b[:, 4], color=BLUE_PALE, label="90% of futures", linewidth=0)
        ax.fill_between(m, b[:, 1], b[:, 3], color=BLUE_LIGHT, label="Middle 50%", linewidth=0)
        ax.plot(m, b[:, 2], color=BLUE, linewidth=2, label="Typical (median)")
        ax.axhline(sc.goal, color=INK, linestyle="--", linewidth=1.2)
        ax.text(m[0], sc.goal, f" Goal {money(sc.goal)}", va="bottom", ha="left", color=INK, fontsize=9)
        if sc.crash or sc.glide_to_cash:
            ax.axvspan(len(b) - 12, len(b), color="#f2f2f2", zorder=0)
            ax.text(len(b) - 11.5, ax.get_ylim()[1], " final year", color=MUTED, fontsize=8, va="top")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
        ax.set_xlabel("Month", color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        style(ax)
        return as_image(fig)

    @render.image(delete_file=True)
    def curve_plot():
        r = ok()
        if not r:
            return None
        c, sc, s = r["res"].contribution_curve, r["sc"], chosen_stats()
        fig, ax = new_ax(4.8, 3.0)
        ax.plot(c["monthly"], c["p_goal"], color=BLUE, linewidth=2)
        ax.axhline(0.8, color=MUTED, linestyle=":", linewidth=1)
        ax.text(c["monthly"].iloc[0], 0.8, " 80% confidence", va="bottom", color=MUTED, fontsize=8)
        ax.plot([sc.monthly], [s["p_goal"]], "o", color=BLUE, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"You: {money(sc.monthly)} → {s['p_goal']:.0%}", (sc.monthly, s["p_goal"]),
                    textcoords="offset points", xytext=(8, 10 if s["p_goal"] < 0.25 else -14),
                    color=INK, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.set_xlabel("Monthly investment", color=MUTED, fontsize=9)
        style(ax)
        return as_image(fig)

    @render.ui
    def compare_table():
        r = ok()
        if not r:
            return None
        res = r["res"]
        rows = []
        for name, s in res.stats.items():
            label = name + ("  ★ your plan" if name == res.chosen else "")
            rows.append({"Strategy": label, "Chance of goal": f"{s['p_goal']:.1%}",
                         "Typical": money(s["median"]), "Bad case": money(s["bad_case"]),
                         "Needed for 80%": f"{money(s['needed_80'])}/mo"})
        return ui.HTML(pd.DataFrame(rows).to_html(index=False, classes="table table-sm", border=0))

    @render.ui
    def stress_table():
        r = ok()
        if not r:
            return None
        t = r["res"].stress.copy()
        t["Chance of reaching goal"] = t["Chance of reaching goal"].map(lambda v: f"{v:.1%}")
        t["Median balance"] = t["Median balance"].map(money)
        glide = r["sc"].glide_to_cash
        note = ui.p("Your recommended mix, with the first years simulated normally and a real crash year "
                    "replacing the final 12 months (the worst possible timing). "
                    + ("Includes moving gradually into cash during the final year." if glide else
                       "Try 'Move gradually into cash' under Advanced options to see how much it helps."),
                    class_="small text-muted")
        return ui.TagList(ui.HTML(t.to_html(index=False, classes="table table-sm", border=0)), note)

    # ------------------------------------------------------------------ AI summary
    def facts():
        r = ok()
        res, sc, s = r["res"], r["sc"], chosen_stats()
        alloc = {t: round(x * 100) for t, x in zip(res.tickers, res.weights[res.chosen]) if x >= 0.005}
        crash = res.stress.iloc[1:]
        worst = crash.loc[crash["Chance of reaching goal"].idxmin()]
        return {
            "goal": round(sc.goal), "years": sc.years, "monthly_contribution": round(sc.monthly),
            "starting_balance": round(sc.start), "objective": res.chosen,
            "chance_of_reaching_goal_pct": round(s["p_goal"] * 100, 1),
            "typical_final_balance": round(s["median"]), "bad_case_final_balance": round(s["bad_case"]),
            "monthly_needed_for_80pct": round(s["needed_80"]),
            "allocation_pct": alloc,
            "stress_test_crash": worst["Scenario"],
            "chance_of_reaching_goal_if_that_crash_hits_in_final_year_pct":
                round(worst["Chance of reaching goal"] * 100, 1),
        }

    def number_check(text, f):
        allowed = set()
        def add(v):
            if isinstance(v, dict):
                [add(x) for x in v.values()]
            elif isinstance(v, (int, float)):
                allowed.update({float(v), float(round(v))})
        add(f)
        allowed.update({80.0, 5.0, 2008.0, 2009.0, 2019.0, 2020.0, 2022.0, 12.0, 100.0})
        found = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text)]
        bad = [n for n in found if not any(abs(n - a) < 0.051 for a in allowed)]
        return bad

    @reactive.calc
    @reactive.event(input.ai)
    def ai_text():
        if not ok():
            return {"error": "Run a valid plan first."}
        try:
            from dotenv import load_dotenv
            load_dotenv(os.getenv("GOALPATH_ENV", ".env"))
            load_dotenv()
        except ImportError:
            pass
        if not os.getenv("OPENAI_API_KEY"):
            return {"error": "AI summary is off: no OPENAI_API_KEY found on this server."}
        f = facts()
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import PromptTemplate
            from langchain_openai import ChatOpenAI
            prompt = PromptTemplate.from_template(
                "You explain investment planning results to a recent college grad. Use ONLY the numbers "
                "in the JSON below. Do not create, estimate, or re-round any numbers. Write dollar amounts "
                "in full (like $60,000). Do not predict the market or suggest other investments. "
                "Write 4 short, friendly sentences in plain language, and end with one clear takeaway. "
                "Describe the stress test as a what-if, in words like: 'If a crash like 2008 hit in your "
                "final year, your chance would drop to X%.' Never call it the chance of a crash happening. "
                "Describe the bad case as an outcome only 5% of futures fall below. Do not repeat or mention "
                "these instructions.\n\n"
                "Results JSON: {facts}")
            chain = prompt | ChatOpenAI(model=os.getenv("GOALPATH_LLM_MODEL", "gpt-5-mini")) | StrOutputParser()
            text = chain.invoke({"facts": json.dumps(f)})
        except Exception as e:
            return {"error": f"AI summary failed: {e}"}
        return {"text": text, "bad": number_check(text, f)}

    @render.ui
    def ai_summary():
        if input.ai() == 0:
            return ui.p("Click the button to have the AI explain your results. It only receives the "
                        "numbers calculated above.", class_="small text-muted mt-2")
        a = ai_text()
        if "error" in a:
            return ui.div(a["error"], class_="alert alert-warning mt-2")
        check = ("✅ Number check passed: every number came from the model." if not a["bad"]
                 else f"⚠️ Number check: these numbers were not in the model output: {a['bad']}")
        return ui.TagList(ui.p(a["text"], class_="mt-2"), ui.p(check, class_="small"))


app = App(app_ui, server)
