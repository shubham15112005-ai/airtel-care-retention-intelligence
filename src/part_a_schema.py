import pandas as pd


SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04",
                    "P05", "P06", "P07", "P08"]
    },
    "city": {
        "type": "str",
        "required": True
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 0,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 12
    },
    "autopay": {
        "type": "bool",
        "required": True,
        "allowed": [True, False]
    }
}


def validate_records(df):

    errors = []

    for column, rules in SCHEMA.items():

        if column not in df.columns:
            errors.append(f"Missing column: {column}")
            continue

        if rules["required"] and df[column].isna().any():
            errors.append(f"Null values found: {column}")

        if "allowed" in rules:
            invalid = ~df[column].isin(rules["allowed"])

            if invalid.any():
                errors.append(
                    f"Invalid values in {column}: "
                    f"{df.loc[invalid, column].unique()}"
                )

        if "min" in rules:
            if (df[column] < rules["min"]).any():
                errors.append(f"Values below minimum: {column}")

        if "max" in rules:
            if (df[column] > rules["max"]).any():
                errors.append(f"Values above maximum: {column}")

    return errors


if __name__ == "__main__":

    df = pd.read_csv("data/raw_subscribers.csv")

    errors = validate_records(df)

    if errors:
        print("Validation errors:")
        for error in errors:
            print("-", error)
    else:
        print("Schema validation completed.")