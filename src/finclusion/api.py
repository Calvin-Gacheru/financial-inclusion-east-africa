"""Bank-account propensity API: `uvicorn finclusion.api:app --reload` then open /docs.

Use case: a bank, SACCO or fintech sizing outreach. It scores how closely a person's profile
matches people who already hold accounts. It is a planning tool, not a credit decision.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from .data import CATEGORICAL, NUMERIC
from .drift import log_prediction

app = FastAPI(title="East Africa Financial Inclusion API", version="1.0.0")
# Prometheus metrics (request counts, latency histograms) at GET /metrics.
Instrumentator().instrument(app).expose(app, include_in_schema=False)


class Respondent(BaseModel):
    country: Literal["Kenya", "Rwanda", "Tanzania", "Uganda"]
    location_type: Literal["Rural", "Urban"]
    cellphone_access: Literal["Yes", "No"] = "Yes"
    household_size: int = Field(4, ge=1, le=30)
    age_of_respondent: int = Field(..., ge=16, le=100, examples=[29])
    gender_of_respondent: Literal["Female", "Male"]
    relationship_with_head: Literal["Head of Household", "Spouse", "Child", "Parent",
                                    "Other relative", "Other non-relatives"] = "Head of Household"
    marital_status: Literal["Married/Living together", "Single/Never Married", "Widowed",
                            "Divorced/Seperated", "Other/Dont know"] = "Single/Never Married"
    education_level: Literal["No formal education", "Primary education",
                             "Secondary education", "Vocational/Specialised training",
                             "Tertiary education", "Other/Dont know/RTA"]
    job_type: Literal["Self employed", "Informally employed", "Farming and Fishing",
                      "Remittance Dependent", "Other Income", "Formally employed Private",
                      "No Income", "Formally employed Government", "Government Dependent",
                      "Dont Know/Refuse to answer"]


class Propensity(BaseModel):
    probability_banked: float
    likely_banked: bool
    propensity: Literal["low", "medium", "high"]


@lru_cache(maxsize=1)
def bundle() -> dict:
    path = Path(os.getenv("MODEL_PATH", "models/inclusion_model.joblib"))
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `make all` first.")
    return joblib.load(path)


@app.get("/health")
def health() -> dict:
    try:
        m = bundle()["metrics"]
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    return {"status": "ok", "model": m["best_model"], "test_roc_auc": m["test_roc_auc"]}


@app.post("/predict", response_model=Propensity)
def predict(r: Respondent) -> Propensity:
    b = bundle()
    X = pd.DataFrame([r.model_dump()])[NUMERIC + CATEGORICAL]
    p = float(b["pipeline"].predict_proba(X)[0, 1])
    log_prediction({"endpoint": "predict", **X.iloc[0].to_dict(), "score": p})
    thr = b["threshold"]
    level = "high" if p >= thr else "medium" if p >= thr / 2 else "low"
    return Propensity(probability_banked=round(p, 4), likely_banked=p >= thr, propensity=level)
