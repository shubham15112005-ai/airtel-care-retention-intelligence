import sqlite3
import json
import numpy as np
import pandas as pd

from pathlib import Path
from scipy import stats

BASE = Path(__file__).resolve().parent.parent

DB = BASE / "data" / "care.db"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

RANDOM_SEED = 42


def load_tickets():

    conn = sqlite3.connect(DB)

    df = pd.read_sql_query(
        "SELECT * FROM tickets",
        conn
    )

    conn.close()

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    return df.dropna(
        subset=["resolution_hours", "created_at"]
    )


def descriptive_statistics(df):

    x = df["resolution_hours"]

    result = {
        "n": int(x.count()),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "std_sample": float(x.std(ddof=1)),
        "std_population": float(x.std(ddof=0)),
        "skew": float(x.skew()),
        "p95": float(x.quantile(0.95))
    }

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df["outlier"] = (
        (x < lower) | (x > upper)
    )

    result["outliers"] = int(
        df["outlier"].sum()
    )

    pd.DataFrame(
        result.items(),
        columns=["metric", "value"]
    ).to_csv(
        OUTPUT / "part_c_stats.csv",
        index=False
    )

    return result


def sampling_experiment(df):

    rng = np.random.default_rng(RANDOM_SEED)

    sample1 = df.sample(
        n=min(400, len(df)),
        random_state=RANDOM_SEED
    )

    sample2 = (
        df.groupby("city", group_keys=False)
        .apply(
            lambda x: x.sample(
                n=max(1, round(400 * len(x) / len(df))),
                random_state=RANDOM_SEED
            )
        )
        .head(400)
    )

    results = []

    for name, sample in [
        ("simple_random", sample1),
        ("stratified_city", sample2)
    ]:

        values = sample["resolution_hours"]

        results.append({
            "method": name,
            "n": len(values),
            "mean": values.mean(),
            "std": values.std(ddof=1)
        })

    pd.DataFrame(results).to_csv(
        OUTPUT / "sampling.csv",
        index=False
    )


def hypothesis_tests(df):

    results = []

    # T1: Mean resolution time below 24 hours
    x = df["resolution_hours"].dropna()

    test = stats.ttest_1samp(
        x,
        popmean=24,
        alternative="less"
    )

    results.append({
        "test": "T1_one_sample",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    # T2: Weekday versus weekend
    weekday = df[
        df["created_at"].dt.dayofweek < 5
    ]["resolution_hours"].dropna()

    weekend = df[
        df["created_at"].dt.dayofweek >= 5
    ]["resolution_hours"].dropna()

    test = stats.ttest_ind(
        weekday,
        weekend,
        equal_var=False
    )

    results.append({
        "test": "T2_weekday_weekend",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    # T3: City comparison
    cities = [
        x["resolution_hours"].values
        for _, x in df.groupby("city")
        if len(x) >= 2
    ]

    test = stats.kruskal(*cities)

    results.append({
        "test": "T3_city_kruskal",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    # T4: One-way ANOVA across cities
    test = stats.f_oneway(*cities)

    results.append({
        "test": "T4_city_anova",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    # T5: City and channel independence
    contingency = pd.crosstab(
        df["city"],
        df["channel"]
    )

    test = stats.chi2_contingency(
        contingency
    )

    results.append({
        "test": "T5_city_channel",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    # T6: Priority and resolution relationship
    contingency = pd.crosstab(
        df["priority"],
        df["category"]
    )

    test = stats.chi2_contingency(
        contingency
    )

    results.append({
        "test": "T6_priority_category",
        "statistic": test.statistic,
        "p_value": test.pvalue
    })

    result_df = pd.DataFrame(results)

    result_df["decision"] = np.where(
        result_df["p_value"] < 0.05,
        "Reject H0",
        "Fail to reject H0"
    )

    result_df.to_csv(
        OUTPUT / "hypothesis_tests.csv",
        index=False
    )

    return result_df


def confidence_intervals(df):

    results = []

    for city, group in df.groupby("city"):

        x = group["resolution_hours"].dropna()

        if len(x) < 2:
            continue

        mean = x.mean()

        sem = stats.sem(x)

        interval = stats.t.interval(
            0.95,
            len(x) - 1,
            loc=mean,
            scale=sem
        )

        results.append({
            "city": city,
            "n": len(x),
            "mean": mean,
            "ci_lower": interval[0],
            "ci_upper": interval[1]
        })

    pd.DataFrame(results).to_csv(
        OUTPUT / "confidence_intervals.csv",
        index=False
    )


def main():

    print("PART C: STATISTICAL ANALYSIS")

    df = load_tickets()

    print("Tickets analysed:", len(df))

    statistics = descriptive_statistics(df)

    print("\nDescriptive statistics:")
    print(json.dumps(statistics, indent=4))

    sampling_experiment(df)

    print("\nSampling experiment completed.")

    tests = hypothesis_tests(df)

    print("\nHypothesis testing:")
    print(tests.to_string(index=False))

    confidence_intervals(df)

    print("\nConfidence intervals generated.")

    print("\nPART C ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()