"""Inclusion gaps: who is left out, and how much of each gap remains after controls?

1. Raw banked rates by group, with Wilson 95% confidence intervals.
2. A logistic regression with country fixed effects: adjusted odds ratios with 95% CIs.
3. Raw vs adjusted gender and rural gaps (average marginal effects).
4. "Near-banked" segment: unbanked respondents whose profile looks like banked ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .data import EDUCATION_ORDER, TARGET, load

REPORT_DIR, MODEL_DIR = Path("reports"), Path("models")
GROUPS = ["country", "location_type", "gender_of_respondent", "cellphone_access",
          "education_level", "job_type", "age_band"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def group_rates(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col)[TARGET].agg(["sum", "size"]).rename(columns={"sum": "k", "size": "n"})
    g["rate"] = g.k / g.n
    ci = [wilson(int(k), int(n)) for k, n in zip(g.k, g.n)]
    g["lo"], g["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return g.sort_values("rate")


def fit_logit(df: pd.DataFrame):
    d = df.copy()
    d["education"] = pd.Categorical(
        d.education_level.where(d.education_level.isin(EDUCATION_ORDER), "No formal education"),
        categories=EDUCATION_ORDER)
    d["female"] = (d.gender_of_respondent == "Female").astype(int)
    d["rural"] = (d.location_type == "Rural").astype(int)
    d["phone"] = (d.cellphone_access == "Yes").astype(int)
    d["age10"] = d.age_of_respondent / 10
    formula = (f"{TARGET} ~ female + rural + phone + age10 + I(age10**2) + household_size"
               " + C(education) + C(job_type, Treatment('Informally employed'))"
               " + C(country, Treatment('Rwanda'))")
    return smf.logit(formula, data=d).fit(disp=False, cov_type="HC1"), d


def pretty(term: str) -> str:
    for a, b in [("C(education)[T.", "Education: "), ("C(country, Treatment('Rwanda'))[T.",
                 "Country: "), ("C(job_type, Treatment('Informally employed'))[T.", "Job: ")]:
        term = term.replace(a, b)
    names = {"female": "Female (vs male)", "rural": "Rural (vs urban)",
             "phone": "Has cellphone access", "age10": "Age (per +10 years)",
             "household_size": "Household size (per person)"}
    term = names.get(term, term)
    return term.replace("]", "").replace("I(age10 ** 2)", "Age² (curvature)")


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    df = load()
    df["age_band"] = pd.cut(df.age_of_respondent, [15, 24, 34, 44, 54, 64, 120],
                            labels=["16-24", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str)

    rates = {c: group_rates(df, c) for c in GROUPS}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, col in zip(axes.ravel(), GROUPS):
        r = rates[col]
        ax.barh(r.index.astype(str), r.rate * 100, xerr=[(r.rate - r.lo) * 100,
                (r.hi - r.rate) * 100], color="#264653", alpha=0.85, capsize=2)
        ax.axvline(df[TARGET].mean() * 100, color="#e76f51", ls="--", lw=1)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("% with a bank account")
        ax.tick_params(axis="y", labelsize=8)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(0, 0.5, f"Dashed line = overall rate\n({df[TARGET].mean():.1%})\n\n"
                          "Error bars = Wilson 95% CI\n\nn = 23,524 adults\nFinScope 2016–2018",
                          fontsize=11, va="center")
    fig.suptitle("Who has a bank account in East Africa?", fontsize=14)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "inclusion_gaps.png", dpi=150)

    res, d = fit_logit(df)
    ci = res.conf_int()
    odds = pd.DataFrame({"odds_ratio": np.exp(res.params), "lo": np.exp(ci[0]),
                         "hi": np.exp(ci[1]), "p_value": res.pvalues}).drop("Intercept")
    odds.index = [pretty(t) for t in odds.index]
    odds = odds.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8, 7))
    sig = odds.p_value < 0.05
    ax.errorbar(odds.odds_ratio, range(len(odds)), xerr=[odds.odds_ratio - odds.lo,
                odds.hi - odds.odds_ratio], fmt="o", color="#264653", ecolor="#8ab17d")
    ax.scatter(odds.odds_ratio[~sig], np.arange(len(odds))[~sig.to_numpy()], color="#bbb",
               zorder=3, label="not significant (p ≥ 0.05)")
    ax.set_yticks(range(len(odds)), odds.index, fontsize=8)
    ax.axvline(1, color="#e76f51", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Adjusted odds ratio (log scale, 95% CI)")
    ax.set_title("What predicts having a bank account, holding the rest constant?\n"
                 "(reference: Rwanda, male, urban, no formal education, informally employed)",
                 fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "odds_ratios.png", dpi=150)

    me = res.get_margeff(at="overall").summary_frame()
    raw_gender = (df[df.gender_of_respondent == "Male"][TARGET].mean() -
                  df[df.gender_of_respondent == "Female"][TARGET].mean())
    raw_rural = (df[df.location_type == "Urban"][TARGET].mean() -
                 df[df.location_type == "Rural"][TARGET].mean())
    gaps = {
        "gender_gap_raw_pts": round(raw_gender * 100, 2),
        "gender_gap_adjusted_pts": round(float(-me.loc["female", "dy/dx"]) * 100, 2),
        "rural_gap_raw_pts": round(raw_rural * 100, 2),
        "rural_gap_adjusted_pts": round(float(-me.loc["rural", "dy/dx"]) * 100, 2),
        "phone_effect_adjusted_pts": round(float(me.loc["phone", "dy/dx"]) * 100, 2),
    }

    near = {}
    pred_path = MODEL_DIR / "test_predictions.csv"
    if pred_path.exists():
        te = pd.read_csv(pred_path)
        thr = json.loads((REPORT_DIR / "metrics.json").read_text())["f1_threshold"]
        unbanked = te[te.y == 0]
        for c, g in unbanked.groupby("country"):
            near[c] = {"unbanked_in_test": int(len(g)),
                       "near_banked_share": round(float((g.p >= thr).mean()), 3)}
        nb = unbanked[unbanked.p >= thr]
        near["profile_of_near_banked"] = {
            "share_urban": round(float((nb.location_type == "Urban").mean()), 3),
            "share_with_phone": round(float((nb.cellphone_access == "Yes").mean()), 3),
            "top_jobs": nb.job_type.value_counts(normalize=True).head(3).round(3).to_dict(),
            "top_education": nb.education_level.value_counts(normalize=True).head(3)
            .round(3).to_dict(),
        }

    out = {
        "overall_banked_rate": round(float(df[TARGET].mean()), 4),
        "group_rates": {c: rates[c][["rate", "lo", "hi", "n"]].round(4).reset_index()
                        .to_dict(orient="records") for c in GROUPS},
        "adjusted_odds_ratios": odds.round(4).reset_index(names="term")
        .to_dict(orient="records"),
        "logit_pseudo_r2": round(float(res.prsquared), 4),
        "gaps": gaps,
        "near_banked": near,
    }
    (REPORT_DIR / "insights.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"gaps": gaps, "near_banked": near, "pseudo_r2": out["logit_pseudo_r2"]},
                     indent=2))


if __name__ == "__main__":
    main()
