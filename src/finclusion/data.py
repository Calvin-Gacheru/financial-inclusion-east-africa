"""Download, verify and prepare the FinScope "Financial Inclusion in Africa" survey data.

23,524 adults surveyed in Kenya (2018), Rwanda (2016), Tanzania (2017) and Uganda (2018) by
the Financial Sector Deepening network (FinScope surveys), released through Zindi.

The file is published by Zindi behind a login, so the pipeline fetches it from public GitHub
mirrors and **checks its SHA-256 fingerprint**. Every mirror must be byte-for-byte identical
to the original, or the download is rejected. You can also download `Train.csv` from
https://zindi.africa/competitions/financial-inclusion-in-africa/data and save it as
`data/raw/financial_inclusion.csv`.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

SHA256 = "05c0e0801e85eaccd1457012a2af155da77d1ebb3c48371949faea231741ed34"
MIRRORS = [
    "https://raw.githubusercontent.com/PrinceMwenye/Financial-Inclusion-in-Africa/master/Train_v2.csv",
    "https://raw.githubusercontent.com/datascientist-kenn/Zindi-Financial-Inclusion-in-Africa/master/Train_v2.csv",
    "https://raw.githubusercontent.com/EngIbrah/Financial-Inclusion-in-Africa-Zindi-Competition/main/data/Train.csv",
    "https://raw.githubusercontent.com/mezdourcheima/Financial-Inclusion-in-Africa/main/Train.csv",
]
RAW = Path("data/raw/financial_inclusion.csv")
TARGET = "has_bank_account"

CATEGORICAL = ["country", "location_type", "cellphone_access", "gender_of_respondent",
               "relationship_with_head", "marital_status", "education_level", "job_type"]
NUMERIC = ["household_size", "age_of_respondent"]

EDUCATION_ORDER = ["No formal education", "Primary education", "Secondary education",
                   "Vocational/Specialised training", "Tertiary education"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(force: bool = False) -> Path:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists() and not force and sha256(RAW) == SHA256:
        return RAW
    errors = []
    for url in MIRRORS:
        try:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, RAW)
            if sha256(RAW) == SHA256:
                print("checksum OK")
                return RAW
            errors.append(f"{url}: checksum mismatch")
        except OSError as e:
            errors.append(f"{url}: {e}")
    RAW.unlink(missing_ok=True)
    raise RuntimeError("Could not obtain a verified copy:\n" + "\n".join(errors))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "bank_account" in df:
        df[TARGET] = (df["bank_account"] == "Yes").astype(int)
        df = df.drop(columns="bank_account")
    # The survey codes "Other/Dont know/RTA" and "6" for unknown education: one category.
    df["education_level"] = df["education_level"].replace({"6": "Other/Dont know/RTA"})
    df["marital_status"] = df["marital_status"].replace({"Dont know": "Other/Dont know"})
    return df


def load() -> pd.DataFrame:
    from .validate import validate_raw
    return clean(validate_raw(pd.read_csv(download())))


def main() -> None:
    df = load()
    print(f"{len(df):,} respondents | banked {df[TARGET].mean():.1%}")
    print(df.groupby(["country", "year"])[TARGET].agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
