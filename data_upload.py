import pandas as pd


CSV_ENCODINGS = ("utf-8-sig", "utf-8", "windows-1256", "latin-1")


def _reset_stream(uploaded_file):
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)


def _read_csv_with_fallback(uploaded_file):
    last_error = None

    for encoding in CSV_ENCODINGS:
        try:
            _reset_stream(uploaded_file)
            df = pd.read_csv(uploaded_file, encoding=encoding)

            # Retry with detected delimiter if file looks semicolon- or tab-separated
            if df.shape[1] == 1 and len(df.columns) == 1:
                header = str(df.columns[0])
                for sep in (";", "\t"):
                    if sep in header:
                        _reset_stream(uploaded_file)
                        candidate = pd.read_csv(
                            uploaded_file,
                            encoding=encoding,
                            sep=sep,
                        )
                        if candidate.shape[1] > 1:
                            return candidate

            return df
        except UnicodeDecodeError as e:
            last_error = e
            continue

    raise ValueError(
        f"Unable to decode CSV file with supported encodings ({', '.join(CSV_ENCODINGS)}): {last_error}"
    )


def load_data(uploaded_file):
    """Load a CSV or Excel file with encoding/delimiter fallbacks."""
    try:
        file_name = uploaded_file.name.lower()
        _reset_stream(uploaded_file)

        if file_name.endswith(".csv"):
            return _read_csv_with_fallback(uploaded_file)

        if file_name.endswith(".xlsx"):
            return pd.read_excel(uploaded_file, engine="openpyxl")

        if file_name.endswith(".xls"):
            try:
                return pd.read_excel(uploaded_file, engine="xlrd")
            except ImportError as e:
                raise ValueError(
                    "Reading legacy .xls files requires the 'xlrd' package. "
                    "Install it with: pip install xlrd"
                ) from e

        raise ValueError("Unsupported file format. Upload CSV or Excel (.csv, .xlsx, .xls).")

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error loading file: {e}") from e


def get_dataset_info(df):
    """Get basic information about the dataset."""
    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    datetime_columns = df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns.tolist()

    statistics = pd.DataFrame() if df.empty else df.describe(include="all")

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "first_rows": df.head(),
        "last_rows": df.tail(),
        "statistics": statistics,
    }
