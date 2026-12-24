import pandas as pd


def load_data(uploaded_file):
    """Load a CSV or Excel file."""
    try:
        file_name = uploaded_file.name.lower()

        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif file_name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)

        else:
            raise ValueError("Unsupported file format. Upload CSV or Excel.")

        return df

    except Exception as e:
        raise ValueError(f"Error loading file: {e}")


def get_dataset_info(df):
    """Get basic information about the dataset."""

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "first_rows": df.head(),
        "last_rows": df.tail(),
        "statistics": df.describe(include="all")
    }