import pandas as pd


def handle_missing_values(df, strategy, columns=None, fill_value=None):
    """Handle missing values without unexpectedly deleting rows."""

    result = df.copy()

    if columns is None:
        columns = result.columns.tolist()

    columns = [col for col in columns if col in result.columns]

    if not columns:
        return result

    if strategy == "drop":
        return result.dropna(subset=columns).reset_index(drop=True)

    for col in columns:

        if not result[col].isnull().any():
            continue

        if strategy == "mean":
            if pd.api.types.is_numeric_dtype(result[col]):
                value = result[col].mean()
            else:
                modes = result[col].mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else None

        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(result[col]):
                value = result[col].median()
            else:
                modes = result[col].mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else None

        elif strategy == "mode":
            modes = result[col].mode(dropna=True)
            value = modes.iloc[0] if not modes.empty else None

        elif strategy == "constant":
            if fill_value is None or str(fill_value) == "":
                raise ValueError("Please enter a replacement value.")

            value = fill_value

            if pd.api.types.is_numeric_dtype(result[col]):
                try:
                    value = pd.to_numeric(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Replacement value for '{col}' must be a number."
                    )

        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        if value is not None and pd.notna(value):
            result[col] = result[col].fillna(value)

    return result


def remove_duplicates(df):
    """Remove duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def convert_data_types(df, conversions):
    """Convert columns to requested data types."""

    result = df.copy()

    for column, target_type in conversions.items():

        if column not in result.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        if target_type == "numeric":
            result[column] = pd.to_numeric(
                result[column], errors="coerce"
            )

        elif target_type == "string":
            result[column] = result[column].astype("string")

        elif target_type == "datetime":
            result[column] = pd.to_datetime(
                result[column], errors="coerce"
            )

        elif target_type == "category":
            result[column] = result[column].astype("category")

        else:
            raise ValueError(f"Unsupported data type: {target_type}")

    return result


def detect_outliers_iqr(df, columns):
    """Detect outliers using IQR method."""

    result = {}

    for col in columns:

        if col not in df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        values = df[col].dropna()

        if values.empty:
            result[col] = []
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (
            (df[col] < lower_bound)
            | (df[col] > upper_bound)
        )

        result[col] = df.index[mask.fillna(False)].tolist()

    return result


def remove_outliers_iqr(df, columns):
    """Remove outliers using IQR method."""

    result = df.copy()

    for col in columns:

        if col not in result.columns:
            continue

        if not pd.api.types.is_numeric_dtype(result[col]):
            continue

        values = result[col].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        result = result[
            result[col].isna()
            | result[col].between(lower_bound, upper_bound)
        ]

    return result.reset_index(drop=True)