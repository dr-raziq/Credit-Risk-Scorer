from pathlib import Path
import sqlite3
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
KEY = ["month", "grade", "term", "status", "purpose", "dti_band"]

def extract(path):
    cols = ["id", "issue_d", "term", "grade", "loan_status", "funded_amnt","purpose","dti"]
    parts, seen = [], set()
    for chunk in pd.read_csv(path, usecols=cols, dtype=str, chunksize=100000):
        notes = chunk.id.str.startswith(("Total amount funded in policy code", "Loans that do not meet the credit"), na=False)
        d = chunk.loc[~notes].copy()
        if d.drop(columns="dti").isna().any().any() or not d.id.str.isdigit().all():
            raise ValueError("Incomplete loan or unknown non-loan row")
        if d.id.duplicated().any() or not seen.isdisjoint(d.id):
            raise ValueError("Duplicate loan ID")
        seen.update(d.id)
        d["month"] = pd.to_datetime(d.issue_d, format="%b-%Y").dt.strftime("%Y-%m")
        d["term"] = d.term.str.strip().str.replace(" months", "", regex=False).astype(int)
        d["grade"] = d.grade.str.strip().str.upper()
        d["status"] = d.loan_status.str.strip()
        ratio = pd.to_numeric(d.dti, errors="coerce")
        d["dti_band"] = pd.cut(ratio, [0,10,20,30,40,100], right=False, labels=["0-<10","10-<20","20-<30","30-<40","40-<100"]).astype(object).fillna("Review")
        d["purpose"] = d.purpose.str.strip().str.replace("_"," ").str.title()
        d["funded"] = pd.to_numeric(d.funded_amnt)
        if not (d.funded.gt(0) & d.funded.mod(1).eq(0)).all():
            raise ValueError("Expected positive whole-unit funding in this extract")
        parts.append(d.groupby(KEY).agg(loans=("id","size"), funded=("funded","sum")))
    result = pd.concat(parts).groupby(level=KEY).sum().reset_index()
    result["funded"] = result.funded.astype("int64")
    return result

def validate(d):
    if d.empty or d.isna().any().any() or d.duplicated(KEY).any():
        raise ValueError("Empty, incomplete or duplicate monthly group")
    pd.to_datetime(d.month, format="%Y-%m", errors="raise")
    if not d.grade.isin(list("ABCDEFG")).all() or not d.term.isin([36,60]).all():
        raise ValueError("Unexpected grade or term")
    for col in ["funded", "loans"]:
        if not (d[col].gt(0) & d[col].mod(1).eq(0)).all():
            raise ValueError(f"Invalid {col}")

def main():
    raw = len(sys.argv) > 1
    d = extract(sys.argv[1]) if raw else pd.read_csv(DATA / "portfolio.csv.gz")
    validate(d)
    with sqlite3.connect(":memory:") as db:
        d.to_sql("portfolio", db, index=False)
        db.executescript((ROOT / "report.sql").read_text())
        s = pd.read_sql("SELECT * FROM summary ORDER BY vintage, grade, term", db)
        segments = pd.read_sql("SELECT * FROM segments ORDER BY month,grade,term,purpose,dti_band",db)
        cohorts = pd.read_sql("SELECT * FROM cohort_mi",db)
        print(pd.read_sql("SELECT * FROM above_average ORDER BY amount_rank", db).to_string(index=False))
    resolved = d.status.isin(["Charged Off", "Fully Paid"])
    charged = d.status.eq("Charged Off")
    for col, suffix in [("loans",""), ("funded","_funded")]:
        expected = [d[col].sum(), d.loc[resolved,col].sum(), d.loc[charged,col].sum()]
        actual = s[[col,"resolved"+suffix,"charged"+suffix]].sum().tolist()
        if actual != expected:
            raise ValueError("Unmapped status or failed reconciliation")
    if s.duplicated(["vintage","grade","term"]).any():
        raise ValueError("Duplicate report key")
    if (segments.late>segments.active).any() or segments.late.sum()!=d.loc[d.status.str.startswith("Late"),"loans"].sum():
        raise ValueError("Delinquency count mismatch")
    for col in ["loans","resolved","charged","funded","charged_funded"]:
        if segments[col].sum()!=s[col].sum():
            raise ValueError("Segment totals differ")
    print(segments[["active","late","late31"]].sum())
    segments.to_csv(DATA/"segments.csv",index=False)
    cohorts.to_csv(DATA/"cohorts.csv",index=False,float_format="%.8g")
    print(s.iloc[:,3:].sum())
    for key in ["grade","term","vintage"]:
        g = s.groupby(key)[["loans","resolved","charged","charged_funded"]].sum()
        g["coverage"] = g.resolved / g.loans
        g["rate"] = g.charged / g.resolved.replace(0, np.nan)
        print(g.round(5))
    
    print("Monthly volume P25, median, P75:", np.percentile(d.groupby("month").loans.sum(), [25,50,75]))
    if raw:
        d.to_csv(DATA / "portfolio.csv.gz", index=False)
    s.to_csv(DATA / "summary.csv", index=False)
    from dashboard import publish
    publish()

if __name__ == "__main__":
    main()