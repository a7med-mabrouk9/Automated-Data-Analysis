import pandas as pd
import streamlit as st

from data_cleaning import (
    _is_true_numeric,
    convert_data_types,
    detect_outliers_iqr,
    handle_missing_values,
    remove_duplicates,
    remove_outliers_iqr,
)
from data_upload import get_dataset_info, load_data
from eda import (
    analyze_relationship,
    correlation_matrix,
    descriptive_statistics,
    frequency_distribution,
    group_by_analysis,
    numerical_statistics,
)
from export import export_csv, export_excel, export_report
from preprocessing import (
    label_encode,
    minmax_scale,
    one_hot_encode,
    standard_scale,
)
from visualization import (
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    get_correlation_columns,
)


MAX_HISTORY = 10
MULTISELECT_KEYS = (
    "missing_columns",
    "outlier_columns",
    "label_columns",
    "onehot_columns",
    "scaling_columns",
)


def _clear_multiselect_state():
    for key in MULTISELECT_KEYS:
        st.session_state.pop(key, None)


def _prune_multiselect_state(key, valid_options):
    if key in st.session_state:
        valid_set = set(valid_options)
        st.session_state[key] = [
            col for col in st.session_state[key] if col in valid_set
        ]


def _get_file_key(uploaded_file):
    file_id = getattr(uploaded_file, "file_id", None)
    if file_id is not None:
        return file_id
    return (uploaded_file.name, uploaded_file.size)


def _init_or_reload_data(uploaded_file):
    file_key = _get_file_key(uploaded_file)

    if st.session_state.get("uploaded_key") != file_key:
        uploaded_df = load_data(uploaded_file)
        st.session_state.original_df = uploaded_df.copy()
        st.session_state.df = uploaded_df.copy()
        st.session_state.uploaded_key = file_key
        st.session_state.history = []
        st.session_state.encoders = {}
        st.session_state.scalers = {}
        st.session_state.flash = None
        _clear_multiselect_state()

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("encoders", {})
    st.session_state.setdefault("scalers", {})
    st.session_state.setdefault("flash", None)


def _commit_df(new_df, message, level="success", warning=None):
    history = st.session_state.setdefault("history", [])
    history.append(st.session_state.df.copy())
    if len(history) > MAX_HISTORY:
        del history[0]
    st.session_state.df = new_df
    st.session_state.flash = (level, message, warning)
    st.rerun()


def _show_flash():
    flash = st.session_state.pop("flash", None)
    if not flash:
        return
    level, message, warning = flash
    if level == "success":
        st.success(message)
    elif level == "info":
        st.info(message)
    elif level == "error":
        st.error(message)
    if warning:
        st.warning(warning)


def _arrow_safe(df):
    """Avoid Arrow serialization errors on mixed-type summary tables."""
    if df.empty:
        return df
    return df.fillna("").astype(str)


def _get_true_numeric_columns(df):
    return [col for col in df.columns if _is_true_numeric(df[col])]


def _get_categorical_columns(df):
    return df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()


@st.cache_data(show_spinner=False)
def _cached_csv(df):
    return export_csv(df)


@st.cache_data(show_spinner=False)
def _cached_excel(df):
    return export_excel(df)


@st.cache_data(show_spinner=False)
def _cached_report(df):
    return export_report(df)


def render_sidebar_controls():
    st.sidebar.divider()
    history_len = len(st.session_state.get("history", []))

    if st.sidebar.button("Undo Last Change", disabled=history_len == 0):
        st.session_state.df = st.session_state.history.pop()
        st.session_state.flash = ("info", "Reverted the last change.", None)
        st.rerun()

    if st.sidebar.button("Reset to Original Dataset"):
        st.session_state.df = st.session_state.original_df.copy()
        st.session_state.history = []
        st.session_state.encoders = {}
        st.session_state.scalers = {}
        _clear_multiselect_state()
        st.session_state.flash = ("info", "Dataset reset to original upload.", None)
        st.rerun()


def render_dashboard(df):
    st.header("Dashboard")

    info = get_dataset_info(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Column Information")
    st.write("Data Types:", info["data_types"])
    st.write("Numerical Columns:", info["numerical_columns"])
    st.write("Categorical Columns:", info["categorical_columns"])
    st.write("Datetime Columns:", info["datetime_columns"])

    st.subheader("Changes vs. Original Upload")
    original = st.session_state.original_df
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original Rows", len(original))
    col2.metric("Current Rows", len(df), delta=len(df) - len(original))
    col3.metric("Original Columns", len(original.columns))
    col4.metric(
        "Current Columns",
        len(df.columns),
        delta=len(df.columns) - len(original.columns),
    )


def render_data_explorer(df):
    st.header("Data Explorer")

    if df.empty:
        st.info("The dataset has no rows to display.")
        return

    st.subheader("First Rows")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Last Rows")
    st.dataframe(df.tail(), use_container_width=True)

    st.subheader("Dataset Information")
    st.write("Shape:", df.shape)
    st.write("Columns:", df.columns.tolist())
    st.write("Data Types:")
    st.dataframe(
        df.dtypes.astype(str).rename("dtype").to_frame(),
        use_container_width=True,
    )

    st.subheader("Descriptive Statistics")
    st.dataframe(_arrow_safe(descriptive_statistics(df)), use_container_width=True)


def render_data_cleaning(df):
    st.header("Data Cleaning")

    original = st.session_state.original_df

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original Rows", len(original))
    col2.metric("Current Rows", len(df))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.divider()

    # 1. HANDLE MISSING VALUES
    st.subheader("1. Handle Missing Values")

    cols_with_missing = [col for col in df.columns if df[col].isnull().any()]
    _prune_multiselect_state("missing_columns", df.columns.tolist())
    columns = st.multiselect(
        "Select columns",
        df.columns.tolist(),
        default=cols_with_missing,
        key="missing_columns",
    )

    strategy = st.selectbox(
        "Missing Values Strategy",
        ["mean", "median", "mode", "constant", "drop"],
        index=2,
    )

    st.caption(
        "Use mean/median for numeric columns, mode for categorical/boolean columns, "
        "constant for a fixed value, or drop to remove rows with missing values."
    )

    fill_value = None
    if strategy == "constant":
        fill_value = st.text_input("Replacement value")

    if st.button("Apply Missing Values Cleaning"):
        if not columns:
            st.warning("Please select at least one column.")
        else:
            try:
                old_na = int(df.isnull().sum().sum())
                old_rows = len(df)
                non_numeric_selected = [
                    col for col in columns
                    if not _is_true_numeric(df[col]) and df[col].isnull().any()
                ]

                result = handle_missing_values(df, strategy, columns, fill_value)
                new_na = int(result.isnull().sum().sum())
                new_rows = len(result)

                warning = None
                if strategy in ("mean", "median") and non_numeric_selected:
                    warning = (
                        "Non-numeric columns were filled with mode instead of "
                        f"{strategy}: {', '.join(non_numeric_selected)}"
                    )

                _commit_df(
                    result,
                    f"Missing values updated! Missing: {old_na} -> {new_na}, "
                    f"Rows: {old_rows} -> {new_rows}.",
                    warning=warning,
                )
            except ValueError as e:
                st.error(str(e))

    st.divider()

    # 2. REMOVE DUPLICATES
    st.subheader("2. Remove Duplicates")
    dup_count = int(df.duplicated().sum())
    st.write("Duplicate rows found:", dup_count)

    if st.button("Remove Duplicate Rows", disabled=dup_count == 0):
        result = remove_duplicates(df)
        removed = len(df) - len(result)
        _commit_df(result, f"Removed {removed} duplicate row(s).")

    st.divider()

    # 3. CONVERT DATA TYPES
    st.subheader("3. Convert Data Types")

    if not df.columns.tolist():
        st.info("No columns available.")
    else:
        column = st.selectbox("Select column", df.columns.tolist())
        data_type = st.selectbox(
            "New data type",
            ["numeric", "string", "datetime", "category"],
        )

        if st.button("Convert Data Type"):
            try:
                before_dtype = str(df[column].dtype)
                before_na = int(df[column].isna().sum())

                result = convert_data_types(df, {column: data_type})

                after_dtype = str(result[column].dtype)
                after_na = int(result[column].isna().sum())
                newly_missing = max(0, after_na - before_na)

                warning = None
                if newly_missing > 0:
                    warning = (
                        f"{newly_missing} value(s) in '{column}' could not be parsed "
                        f"as {data_type} and were converted to missing (NaN/NaT)."
                    )

                _commit_df(
                    result,
                    f"Converted '{column}' from {before_dtype} to {after_dtype}.",
                    warning=warning,
                )
            except ValueError as e:
                st.error(str(e))

    st.divider()

    # 4. DETECT AND REMOVE OUTLIERS
    st.subheader("4. Detect and Remove Outliers (IQR)")

    numeric_columns = _get_true_numeric_columns(df)

    if numeric_columns:
        _prune_multiselect_state("outlier_columns", numeric_columns)
        selected = st.multiselect(
            "Select numerical columns",
            numeric_columns,
            default=[],
            key="outlier_columns",
        )
        st.caption(
            "Select meaningful numerical columns only (avoid ID or binary indicator columns)."
        )

        low_card_cols = [
            col for col in selected if df[col].nunique(dropna=True) <= 2
        ]
        if low_card_cols:
            st.warning(
                "Binary or constant columns selected "
                f"({', '.join(low_card_cols)}). IQR may flag every minority value as an outlier."
            )

        col1, col2 = st.columns(2)
        if col1.button("Detect Outliers"):
            if not selected:
                st.warning("Please select at least one column.")
            else:
                result = detect_outliers_iqr(df, selected)
                all_indices = set()
                for col, indexes in result.items():
                    all_indices.update(indexes)
                    st.write(f"- **{col}**: {len(indexes)} outlier(s) detected")
                st.info(f"Total unique rows flagged: {len(all_indices)}")

        if col2.button("Remove Outliers"):
            if not selected:
                st.warning("Please select at least one column.")
            else:
                result = remove_outliers_iqr(df, selected)
                removed = len(df) - len(result)
                _commit_df(result, f"Removed {removed} outlier row(s).")
    else:
        st.info("No numerical columns available.")

    st.divider()

    st.subheader("Current Dataset Preview")
    st.dataframe(df.head(50), use_container_width=True)


def render_eda(df):
    st.header("Exploratory Data Analysis")

    if df.empty:
        st.info("The dataset has no rows to analyze.")
        return

    st.subheader("Descriptive Statistics")
    st.dataframe(_arrow_safe(descriptive_statistics(df)), use_container_width=True)

    st.subheader("Numerical Statistics")
    num_stats = numerical_statistics(df)
    if num_stats.empty:
        st.info("No numerical columns available.")
    else:
        st.dataframe(num_stats, use_container_width=True)

    st.divider()

    st.subheader("Frequency Distribution")
    column = st.selectbox("Choose column", df.columns)
    st.dataframe(frequency_distribution(df, column), use_container_width=True)

    st.divider()

    st.subheader("Group By Analysis")
    group_column = st.selectbox("Group column", df.columns, key="group_column")
    operation = st.selectbox(
        "Aggregation",
        ["mean", "sum", "count", "min", "max", "median"],
    )

    if operation in ("mean", "sum", "median"):
        target_options = _get_true_numeric_columns(df)
    else:
        target_options = df.columns.tolist()

    if not target_options:
        st.info(f"No numerical target columns available for '{operation}'.")
    else:
        target_column = st.selectbox(
            "Target column",
            target_options,
            key="target_column",
        )
        if st.button("Run Group By"):
            try:
                result = group_by_analysis(df, group_column, target_column, operation)
                st.dataframe(result, use_container_width=True)
            except ValueError as e:
                st.error(str(e))

    st.divider()

    st.subheader("Correlation Matrix")
    corr = correlation_matrix(df)
    if corr.empty:
        st.info("No numerical columns available.")
    else:
        st.dataframe(corr, use_container_width=True)

    st.subheader("Analyze Relationship")
    col1 = st.selectbox("First column", df.columns, key="rel1")
    col2 = st.selectbox("Second column", df.columns, key="rel2")

    if st.button("Analyze Relationship"):
        try:
            st.dataframe(analyze_relationship(df, col1, col2), use_container_width=True)
        except ValueError as e:
            st.error(str(e))


def render_visualization(df):
    st.header("Data Visualization")

    if df.empty:
        st.info("The dataset has no rows to visualize.")
        return

    chart = st.selectbox(
        "Choose chart",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    numeric_columns = _get_true_numeric_columns(df)
    fig = None

    try:
        if chart == "Histogram":
            if numeric_columns:
                column = st.selectbox("Column", numeric_columns)
                use_custom_bins = st.checkbox("Set custom number of bins", value=False)
                nbins = (
                    st.slider("Number of bins", min_value=5, max_value=100, value=30)
                    if use_custom_bins
                    else None
                )
                fig = create_histogram(df, column, nbins=nbins)
            else:
                st.warning("No numerical columns available.")

        elif chart in ("Bar Chart", "Pie Chart"):
            column = st.selectbox("Column", df.columns)
            default_top = 20 if chart == "Bar Chart" else 15
            top_n = st.slider(
                "Max categories shown",
                min_value=5,
                max_value=50,
                value=default_top,
            )
            include_missing = st.checkbox("Include missing values", value=False)

            if chart == "Bar Chart":
                fig = create_bar_chart(
                    df,
                    column,
                    top_n=top_n,
                    include_missing=include_missing,
                )
            else:
                fig = create_pie_chart(
                    df,
                    column,
                    top_n=top_n,
                    include_missing=include_missing,
                )

        elif chart == "Box Plot":
            if numeric_columns:
                column = st.selectbox("Column", numeric_columns)
                fig = create_box_plot(df, column)
            else:
                st.warning("No numerical columns available.")

        elif chart == "Scatter Plot":
            if len(numeric_columns) >= 2:
                x = st.selectbox("X Axis", numeric_columns)
                y = st.selectbox("Y Axis", numeric_columns, index=1)
                if x == y:
                    st.info("You selected the same column for X and Y axes.")
                fig = create_scatter_plot(df, x, y)
            else:
                st.warning("At least two numerical columns are required.")

        elif chart == "Line Chart":
            if numeric_columns:
                x = st.selectbox("X Axis (sorted)", df.columns.tolist())
                y = st.selectbox("Y Axis", numeric_columns)
                aggregation = st.selectbox(
                    "When X has duplicate values",
                    ["mean", "sum", "median", "none"],
                    index=0,
                )
                if x == y:
                    st.info("You selected the same column for X and Y axes.")
                fig = create_line_chart(df, x, y, aggregation=aggregation)
            else:
                st.warning("At least one numerical column is required for the Y axis.")

        elif chart == "Correlation Heatmap":
            usable_cols, dropped_cols = get_correlation_columns(df)
            if dropped_cols:
                st.info(
                    "Excluded constant or all-missing column(s): "
                    f"{', '.join(dropped_cols)}"
                )
            if len(usable_cols) > 15:
                st.info(
                    f"Showing {len(usable_cols)} columns; cell value labels are "
                    "hidden to keep the heatmap readable."
                )
            fig = create_correlation_heatmap(df)
    except ValueError as e:
        st.error(str(e))
        return

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
        html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
        st.download_button(
            "Download Chart (HTML)",
            data=html_bytes,
            file_name=f"{chart.lower().replace(' ', '_')}.html",
            mime="text/html",
        )


def render_preprocessing(df):
    st.header("Data Preprocessing")

    categorical_columns = _get_categorical_columns(df)
    numeric_columns = _get_true_numeric_columns(df)

    st.subheader("Label Encoding")
    _prune_multiselect_state("label_columns", categorical_columns)
    label_cols = st.multiselect(
        "Select categorical columns",
        categorical_columns,
        key="label_columns",
    )
    if st.button("Apply Label Encoding"):
        if not label_cols:
            st.warning("Please select at least one column.")
        else:
            try:
                result, encoders = label_encode(df, label_cols)
                st.session_state.encoders.update(encoders)
                _commit_df(
                    result,
                    f"Label encoding applied to: {', '.join(label_cols)}.",
                )
            except ValueError as e:
                st.error(str(e))

    st.divider()

    st.subheader("One Hot Encoding")
    _prune_multiselect_state("onehot_columns", categorical_columns)
    onehot_cols = st.multiselect(
        "Select columns",
        categorical_columns,
        key="onehot_columns",
    )
    dummy_na = st.checkbox("Add indicator column for missing values", value=False)
    if st.button("Apply One Hot Encoding"):
        if not onehot_cols:
            st.warning("Please select at least one column.")
        else:
            try:
                result = one_hot_encode(df, onehot_cols, dummy_na=dummy_na)
                added = len(result.columns) - len(df.columns)
                _commit_df(
                    result,
                    f"One-hot encoding completed! Columns changed by {added:+d}.",
                )
            except ValueError as e:
                st.error(str(e))

    st.divider()

    st.subheader("Feature Scaling")
    _prune_multiselect_state("scaling_columns", numeric_columns)
    scale_cols = st.multiselect(
        "Select numerical columns",
        numeric_columns,
        key="scaling_columns",
    )
    method = st.selectbox("Scaling Method", ["StandardScaler", "MinMaxScaler"])
    if st.button("Apply Scaling"):
        if not scale_cols:
            st.warning("Please select at least one column.")
        else:
            try:
                if method == "StandardScaler":
                    result, scaler = standard_scale(df, scale_cols)
                else:
                    result, scaler = minmax_scale(df, scale_cols)
                st.session_state.scalers[method] = {
                    "columns": scale_cols,
                    "scaler": scaler,
                }
                _commit_df(
                    result,
                    f"{method} applied to: {', '.join(scale_cols)}.",
                )
            except ValueError as e:
                st.error(str(e))

    encoders = st.session_state.get("encoders", {})
    scalers = st.session_state.get("scalers", {})
    if encoders or scalers:
        with st.expander("Saved Preprocessing Artifacts"):
            if encoders:
                st.write("Label-encoded columns:", list(encoders.keys()))
            if scalers:
                st.write(
                    "Fitted scalers:",
                    {k: v["columns"] for k, v in scalers.items()},
                )

    st.divider()
    st.subheader("Current Dataset Preview")
    st.dataframe(df.head(50), use_container_width=True)


def render_export(df):
    st.header("Export & Download")

    st.subheader("Download Dataset")

    csv_data = _cached_csv(df)
    st.download_button(
        "Download CSV",
        data=csv_data,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

    try:
        excel_data = _cached_excel(df)
        st.download_button(
            "Download Excel",
            data=excel_data,
            file_name="cleaned_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except ValueError as e:
        st.warning(f"Excel export unavailable: {e}")

    st.divider()

    st.subheader("Download Analysis Report")
    report_data = _cached_report(df)
    st.download_button(
        "Download Report",
        data=report_data,
        file_name="analysis_report.txt",
        mime="text/plain",
    )


PAGES = {
    "Dashboard": render_dashboard,
    "Data Explorer": render_data_explorer,
    "Data Cleaning": render_data_cleaning,
    "EDA": render_eda,
    "Visualization": render_visualization,
    "Data Preprocessing": render_preprocessing,
    "Export & Download": render_export,
}


def main():
    st.set_page_config(
        page_title="Automated Data Analysis",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Automated Data Analysis & Visualization Platform")
    st.write("Upload, clean, analyze and visualize your dataset.")

    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is None:
        st.info("Please upload a dataset to get started.")
        return

    try:
        _init_or_reload_data(uploaded_file)
    except ValueError as e:
        st.error(str(e))
        return

    menu = st.sidebar.radio("Navigation", list(PAGES.keys()))
    render_sidebar_controls()

    _show_flash()
    PAGES[menu](st.session_state.df)


if __name__ == "__main__":
    main()
