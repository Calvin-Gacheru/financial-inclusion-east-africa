import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from finclusion import api
from finclusion.data import CATEGORICAL, NUMERIC, TARGET, clean
from finclusion.insights import group_rates, wilson
from finclusion.train import candidates

EDU = ["No formal education", "Primary education", "Secondary education",
       "Tertiary education"]
JOBS = ["Self employed", "Informally employed", "Farming and Fishing",
        "Formally employed Private"]


def toy(n=600, seed=0) -> pd.DataFrame:
    """Small hand-built frame in the survey's schema, used only to test the code paths."""
    rng = np.random.default_rng(seed)
    edu = rng.choice(EDU, n)
    job = rng.choice(JOBS, n)
    p = 0.03 + 0.25 * (edu == "Tertiary education") + 0.2 * (job == "Formally employed Private")
    return clean(pd.DataFrame({
        "country": rng.choice(["Kenya", "Rwanda", "Tanzania", "Uganda"], n),
        "year": 2018, "uniqueid": [f"u{i}" for i in range(n)],
        "bank_account": np.where(rng.random(n) < p, "Yes", "No"),
        "location_type": rng.choice(["Rural", "Urban"], n),
        "cellphone_access": rng.choice(["Yes", "No"], n, p=[0.8, 0.2]),
        "household_size": rng.integers(1, 10, n), "age_of_respondent": rng.integers(16, 80, n),
        "gender_of_respondent": rng.choice(["Female", "Male"], n),
        "relationship_with_head": rng.choice(["Head of Household", "Spouse", "Child"], n),
        "marital_status": rng.choice(["Married/Living together", "Single/Never Married"], n),
        "education_level": edu, "job_type": job,
    }))


def test_clean_creates_binary_target():
    df = toy()
    assert set(df[TARGET].unique()) <= {0, 1}
    assert "bank_account" not in df


def test_clean_merges_unknown_education_codes():
    df = clean(pd.DataFrame({"education_level": ["6", "Primary education"],
                             "marital_status": ["Dont know", "Widowed"]}))
    assert df.education_level.tolist() == ["Other/Dont know/RTA", "Primary education"]


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo0, hi0 = wilson(0, 20)
    assert lo0 == pytest.approx(0, abs=1e-12) and 0 < hi0 < 0.2


def test_group_rates():
    r = group_rates(toy(), "education_level")
    assert r.rate.idxmax() == "Tertiary education"
    assert (r.lo <= r.rate).all() and (r.rate <= r.hi).all()


def test_model_learns_signal():
    df = toy(1500)
    pipe = candidates()["logistic_regression"].fit(df[NUMERIC + CATEGORICAL], df[TARGET])
    p = pipe.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
    assert p[df.education_level == "Tertiary education"].mean() > p[
        df.education_level == "No formal education"].mean()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    df = toy(1500)
    pipe = candidates()["lightgbm"].fit(df[NUMERIC + CATEGORICAL], df[TARGET])
    joblib.dump({"pipeline": pipe, "threshold": 0.3,
                 "metrics": {"best_model": "lightgbm", "test_roc_auc": 0.86}},
                tmp_path / "m.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    api.bundle.cache_clear()
    yield TestClient(api.app)
    api.bundle.cache_clear()


def test_api(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "http_requests_total" in client.get("/metrics").text
    body = {"country": "Kenya", "location_type": "Urban", "age_of_respondent": 30,
            "gender_of_respondent": "Female", "education_level": "Tertiary education",
            "job_type": "Formally employed Private"}
    r = client.post("/predict", json=body).json()
    assert 0 <= r["probability_banked"] <= 1 and r["propensity"] in {"low", "medium", "high"}
    assert client.post("/predict", json={**body, "country": "Ghana"}).status_code == 422
