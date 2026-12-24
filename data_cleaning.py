import pandas as pd


def handle_missing_values(df, strategy="mean", columns=None, fill_value=None):
    df = df.copy()

    if columns is None:
        columns = df.columns.tolist()

    for col in columns:
        if col not in df.columns:
            continue

        if strategy == "drop":
            df = df.dropna(subset=[col])

        elif strategy == "mean":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())

        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())

        elif strategy == "mode":
            modes = df[col].mode()
            if not modes.empty:
                df[col] = df[col].fillna(modes.iloc[0])

        elif strategy == "constant":
            df[col] = df[col].fillna(fill_value)

        else:
            raise ValueError("Invalid missing values strategy")

    return df


def remove_duplicates(df):
    return df.drop_duplicates().copy()


def convert_data_types(df, type_mapping):
    df = df.copy()

    for col, data_type in type_mapping.items():
        if col not in df.columns:
            continue

        if data_type == "numeric":
            df[col] = pd.to_numeric(df[col], errors="coerce")

        elif data_type == "string":
            df[col] = df[col].astype("string")

        elif data_type == "datetime":
            df[col] = pd.to_datetime(df[col], errors="coerce")

        elif data_type == "category":
            df[col] = df[col].astype("category")

    return df


def detect_outliers_iqr(df, columns=None):
    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    outliers = {}

    for col in columns:
        if col not in df.columns:
            continue

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers[col] = df[
            (df[col] < lower) | (df[col] > upper)
        ].index.tolist()

    return outliers


def remove_outliers_iqr(df, columns=None):
    df = df.copy()

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    for col in columns:
        if col not in df.columns:
            continue

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df = df[(df[col] >= lower) & (df[col] <= upper)]

    return df.copy()