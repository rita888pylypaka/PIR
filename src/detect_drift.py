import json
from pathlib import Path
 
import pandas as pd
 
REFERENCE_PATH = "data/processed/churn_v1.csv"
CURRENT_PATH = "data/monitoring/production_sample.csv"
REPORT_PATH = "reports/drift_report.json"
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
DRIFT_THRESHOLD = 0.2
 
 
def numeric_drift(reference: pd.Series, current: pd.Series) -> dict:
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
 
    if len(ref) == 0 or len(cur) == 0:
        return {"status": "not_enough_data"}
 
    ref_mean = float(ref.mean())
    cur_mean = float(cur.mean())
 
    if ref_mean == 0:
        relative_change = 0.0 if cur_mean == 0 else 1.0
    else:
        relative_change = abs(cur_mean - ref_mean) / abs(ref_mean)
 
    return {
        "reference_mean": ref_mean,
        "current_mean": cur_mean,
        "relative_change": relative_change,
        "drift_detected": relative_change > DRIFT_THRESHOLD,
    }
 
 
def main():
    reference_df = pd.read_csv(REFERENCE_PATH)
    current_df = pd.read_csv(CURRENT_PATH)
 
    results = {}
    for col in NUMERIC_COLUMNS:
        if col in reference_df.columns and col in current_df.columns:
            results[col] = numeric_drift(reference_df[col], current_df[col])
        else:
            results[col] = {"status": "missing_column"}
 
    drifted_columns = [
        col for col, result in results.items()
        if result.get("drift_detected") is True
    ]
 
    report = {
        "reference_data": REFERENCE_PATH,
        "current_data": CURRENT_PATH,
        "threshold": DRIFT_THRESHOLD,
        "drifted_columns": drifted_columns,
        "overall_status": "drift_detected" if drifted_columns else "no_significant_drift",
        "details": results,
    }
 
    Path("reports").mkdir(exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
 
    print(json.dumps(report, indent=2, ensure_ascii=False))
 
 
if __name__ == "__main__":
    main()
