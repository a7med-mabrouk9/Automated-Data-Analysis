import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


MAX_ONE_HOT_UNIQUE = 50


def _is_true_numeric(series):
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def label_encode(df, columns):
    """Label-encode categorical columns while preserving missing values as NA."""
    result = df.copy()
    encoders = {}

    for col in columns:
        if col not in result.columns:
            continue

        if pd.api.types.is_datetime64_any_dtype(result[col]):
            raise ValueError(
                f"Column '{col}' is a datetime column and cannot be label encoded directly."
            )

        non_null_mask = result[col].notna()
        encoded_col = pd.Series(pd.NA, index=result.index, dtype="Int64")

        if non_null_mask.any():
            encoder = LabelEncoder()
            encoded_values = encoder.fit_transform(
                result.loc[non_null_mask, col].astype(str)
            )
            encoded_col.loc[non_null_mask] = encoded_values
            encoders[col] = encoder

        result[col] = encoded_col

    return result, encoders


def one_hot_encode(df, columns, max_unique=MAX_ONE_HOT_UNIQUE, dummy_na=False):
    """One-hot encode categorical columns with cardinality and dtype guards."""
    valid_columns = [col for col in columns if col in df.columns]
    if not valid_columns:
        return df.copy()

    for col in valid_columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(
                f"Column '{col}' is a datetime column and cannot be one-hot encoded directly."
            )

        unique_count = df[col].nunique(dropna=True)
        if unique_count > max_unique:
            raise ValueError(
                f"Column '{col}' has {unique_count} unique values (limit: {max_unique}). "
                "Encoding high-cardinality columns may exhaust memory."
            )

    return pd.get_dummies(
        df,
        columns=valid_columns,
        dummy_na=dummy_na,
        dtype=int,
    )


def _scale_columns(df, columns, scaler):
    result = df.copy()
    valid_columns = [col for col in columns if col in result.columns]

    if not valid_columns or result.empty:
        return result, scaler

    for col in valid_columns:
        if not _is_true_numeric(result[col]):
            raise ValueError(
                f"Column '{col}' is not numeric and cannot be scaled."
            )
        if result[col].dropna().empty:
            raise ValueError(
                f"Column '{col}' contains only missing values and cannot be scaled."
            )

    scaled = scaler.fit_transform(result[valid_columns].astype(float))
    result[valid_columns] = scaled
    return result, scaler


def standard_scale(df, columns):
    return _scale_columns(df, columns, StandardScaler())


def minmax_scale(df, columns):
    return _scale_columns(df, columns, MinMaxScaler())
