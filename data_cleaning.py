import pandas as pd


def _is_true_numeric(series):
    """Return True for numeric dtypes excluding boolean columns."""
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def _get_mode_value(series):
    modes = series.mode(dropna=True)
    return modes.iloc[0] if not modes.empty else None


def _coerce_constant_value(series, fill_value):
    if fill_value is None or str(fill_value).strip() == "":
        raise ValueError("Please enter a non-empty replacement value.")

    raw_value = str(fill_value).strip() if isinstance(fill_value, str) else fill_value

    if _is_true_numeric(series):
        try:
            numeric_value = pd.to_numeric(raw_value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Replacement value for '{series.name}' must be a number."
            ) from e

        if pd.api.types.is_integer_dtype(series.dtype) and not float(numeric_value).is_integer():
            return numeric_value, True
        return numeric_value, False

    if pd.api.types.is_bool_dtype(series):
        lowered = str(raw_value).strip().lower()
        if lowered in ("true", "1", "yes"):
            return True, False
        if lowered in ("false", "0", "no"):
            return False, False
        raise ValueError(
            f"Replacement value for boolean column '{series.name}' must be True or False."
        )

    if pd.api.types.is_datetime64_any_dtype(series):
        dt_value = pd.to_datetime(raw_value, errors="coerce")
        if pd.isna(dt_value):
            raise ValueError(
                f"Replacement value for datetime column '{series.name}' must be a valid date/time."
            )
        if getattr(series.dt, "tz", None) is not None and dt_value.tzinfo is None:
            dt_value = dt_value.tz_localize(series.dt.tz)
        return dt_value, False

    if isinstance(series.dtype, pd.CategoricalDtype):
        return raw_value, False

    return raw_value, False


def handle_missing_values(df, strategy, columns=None, fill_value=None):
    """Handle missing values in selected columns."""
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
            if _is_true_numeric(result[col]):
                value = result[col].mean()
            else:
                value = _get_mode_value(result[col])

        elif strategy == "median":
            if _is_true_numeric(result[col]):
                value = result[col].median()
            else:
                value = _get_mode_value(result[col])

        elif strategy == "mode":
            value = _get_mode_value(result[col])

        elif strategy == "constant":
            value, promote_to_float = _coerce_constant_value(result[col], fill_value)
            if promote_to_float:
                result[col] = result[col].astype("Float64")
            if isinstance(result[col].dtype, pd.CategoricalDtype) and value not in result[col].cat.categories:
                result[col] = result[col].cat.add_categories([value])

        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        if value is not None and pd.notna(value):
            if _is_true_numeric(result[col]) and pd.api.types.is_integer_dtype(result[col].dtype):
                if float(value).is_integer():
                    value = int(value)
                else:
                    result[col] = result[col].astype("Float64")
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
            result[column] = pd.to_numeric(result[column], errors="coerce")

        elif target_type == "string":
            result[column] = result[column].astype("string")

        elif target_type == "datetime":
            result[column] = pd.to_datetime(result[column], errors="coerce")

        elif target_type == "category":
            result[column] = result[column].astype("category")

        else:
            raise ValueError(f"Unsupported data type: {target_type}")

    return result


def _compute_iqr_bounds(series):
    values = series.dropna()
    if values.empty:
        return None
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def detect_outliers_iqr(df, columns):
    """Detect outliers using the IQR method."""
    result = {}

    for col in columns:
        if col not in df.columns or not _is_true_numeric(df[col]):
            continue

        bounds = _compute_iqr_bounds(df[col])
        if bounds is None:
            result[col] = []
            continue

        lower_bound, upper_bound = bounds
        mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        result[col] = df.index[mask.fillna(False)].tolist()

    return result


def remove_outliers_iqr(df, columns):
    """Remove outliers using IQR bounds computed simultaneously on the original data."""
    if df.empty or not columns:
        return df.copy()

    outlier_map = detect_outliers_iqr(df, columns)
    indices_to_drop = set()
    for indexes in outlier_map.values():
        indices_to_drop.update(indexes)

    if not indices_to_drop:
        return df.copy()

    keep_mask = ~df.index.isin(indices_to_drop)
    return df.loc[keep_mask].reset_index(drop=True)
