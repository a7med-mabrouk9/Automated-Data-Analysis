import streamlit as st
import pandas as pd

from data_upload import load_data, get_dataset_info

from data_cleaning import (
    handle_missing_values,
    remove_duplicates,
    convert_data_types,
    detect_outliers_iqr,
    remove_outliers_iqr
)

from preprocessing import (
    label_encode,
    one_hot_encode,
    standard_scale,
    minmax_scale
)

from eda import (
    descriptive_statistics,
    numerical_statistics,
    frequency_distribution,
    group_by_analysis,
    correlation_matrix,
    analyze_relationship
)

from visualization import (
    create_histogram,
    create_bar_chart,
    create_pie_chart,
    create_box_plot,
    create_scatter_plot,
    create_line_chart,
    create_correlation_heatmap
)

from export import export_csv, export_excel, export_report


# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Automated Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Automated Data Analysis & Visualization Platform")
st.write("Upload, clean, analyze and visualize your dataset.")


# =========================
# DATA UPLOAD
# =========================

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Please upload a dataset to get started.")
    st.stop()


try:

    if (
        "uploaded_name" not in st.session_state
        or st.session_state.uploaded_name != uploaded_file.name
    ):

        uploaded_df = load_data(uploaded_file)

        st.session_state.original_df = uploaded_df.copy()
        st.session_state.df = uploaded_df.copy()
        st.session_state.uploaded_name = uploaded_file.name

    if "original_df" not in st.session_state:
        st.session_state.original_df = load_data(uploaded_file).copy()

    if "df" not in st.session_state:
        st.session_state.df = st.session_state.original_df.copy()

    menu = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Explorer",
            "Data Cleaning",
            "EDA",
            "Visualization",
            "Data Preprocessing",
            "Export & Download"
        ]
    )

    df = st.session_state.df.copy()


    # =========================
    # DASHBOARD
    # =========================

    if menu == "Dashboard":

        st.header("Dashboard")

        info = get_dataset_info(df)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

        st.subheader("Column Information")

        st.write("Data Types:", info["data_types"])
        st.write("Numerical Columns:", info["numerical_columns"])
        st.write("Categorical Columns:", info["categorical_columns"])

        st.subheader("Cleaning Comparison")

        original = st.session_state.original_df

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Rows", len(original))
        col2.metric("Current Rows", len(df))

        col3.metric(
            "Rows Removed",
            max(0, len(original) - len(df))
        )


    # =========================
    # DATA EXPLORER
    # =========================

    elif menu == "Data Explorer":

        st.header("Data Explorer")

        st.subheader("First Rows")
        st.dataframe(df.head(), use_container_width=True)

        st.subheader("Last Rows")
        st.dataframe(df.tail(), use_container_width=True)

        st.subheader("Dataset Information")

        st.write("Shape:", df.shape)
        st.write("Columns:", df.columns.tolist())
        st.write("Data Types:")
        st.write(df.dtypes.astype(str))

        st.subheader("Descriptive Statistics")
        st.dataframe(descriptive_statistics(df))


    # =========================
    # DATA CLEANING
    # =========================

    elif menu == "Data Cleaning":

        st.header("Data Cleaning")

        original = st.session_state.original_df
        current = st.session_state.df.copy()

        st.subheader("Dataset Before and After Cleaning")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Original Rows", len(original))
        col2.metric("Current Rows", len(current))

        col3.metric(
            "Missing Values",
            int(current.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(current.duplicated().sum())
        )

        st.divider()

        # 1. HANDLE MISSING VALUES

        st.subheader("1. Handle Missing Values")

        columns = st.multiselect(
            "Select columns",
            current.columns.tolist(),
            default=current.columns.tolist(),
            key="missing_columns"
        )

        strategy = st.selectbox(
            "Missing Values Strategy",
            ["mean", "median", "mode", "constant"],
            index=2
        )

        st.caption(
            "Missing values are filled without deleting rows. "
            "Use mean/median for numerical columns and mode for categorical columns."
        )

        fill_value = None

        if strategy == "constant":
            fill_value = st.text_input("Replacement value")

        if st.button("Apply Missing Values Cleaning"):

            try:

                old_df = st.session_state.df.copy()

                result = handle_missing_values(
                    old_df,
                    strategy,
                    columns,
                    fill_value
                )

                st.session_state.df = result

                st.success("Missing values cleaning completed!")

                col1, col2, col3 = st.columns(3)

                # Always show original dataset row count
                col1.metric(
                    "Rows Before",
                    len(st.session_state.original_df)
                )

                col2.metric(
                    "Rows After",
                    len(result)
                )

                col3.metric(
                    "Missing Values After",
                    int(result.isnull().sum().sum())
                )

                st.subheader("Cleaned Dataset")
                st.dataframe(result, use_container_width=True)

            except Exception as e:
                st.error(str(e))

        st.divider()

        # 2. REMOVE DUPLICATES

        st.subheader("2. Remove Duplicates")

        st.write(
            "Duplicate rows found:",
            int(current.duplicated().sum())
        )

        if st.button("Remove Duplicate Rows"):

            old_df = st.session_state.df.copy()

            result = remove_duplicates(old_df)

            st.session_state.df = result

            st.success("Duplicate removal completed!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Rows Before", len(old_df))
            col2.metric("Rows After", len(result))

            col3.metric(
                "Rows Removed",
                len(old_df) - len(result)
            )

            st.dataframe(result, use_container_width=True)

        st.divider()

        # 3. CONVERT DATA TYPES

        st.subheader("3. Convert Data Types")

        column = st.selectbox(
            "Select column",
            current.columns.tolist()
        )

        data_type = st.selectbox(
            "New data type",
            ["numeric", "string", "datetime", "category"]
        )

        if st.button("Convert Data Type"):

            try:

                old_df = st.session_state.df.copy()

                result = convert_data_types(
                    old_df,
                    {column: data_type}
                )

                st.session_state.df = result

                st.success("Data type conversion completed!")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Before",
                    str(old_df[column].dtype)
                )

                col2.metric(
                    "After",
                    str(result[column].dtype)
                )

                st.dataframe(result, use_container_width=True)

            except Exception as e:
                st.error(str(e))

        st.divider()

        # 4. DETECT AND REMOVE OUTLIERS

        st.subheader("4. Detect and Remove Outliers")

        numeric_columns = [
            col
            for col in current.select_dtypes(include="number").columns
            if current[col].nunique(dropna=True) > 10
            and col.lower() not in ["id", "responseid"]
        ]

        if numeric_columns:

            selected = st.multiselect(
                "Select numerical columns",
                numeric_columns,
                default=[],
                key="outlier_columns"
            )

            st.caption(
                "Choose only meaningful numerical columns. "
                "Country indicator columns and ID columns are excluded."
            )

            if st.button("Detect Outliers"):

                if not selected:
                    st.warning("Please select at least one column.")

                else:

                    result = detect_outliers_iqr(
                        st.session_state.df,
                        selected
                    )

                    for col, indexes in result.items():

                        st.write(
                            f"{col}: {len(indexes)} outliers detected"
                        )

            if st.button("Remove Outliers"):

                if not selected:
                    st.warning("Please select at least one column.")

                else:

                    old_df = st.session_state.df.copy()

                    result = remove_outliers_iqr(
                        old_df,
                        selected
                    )

                    st.session_state.df = result

                    st.success("Outliers removed successfully!")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Rows Before", len(old_df))
                    col2.metric("Rows After", len(result))

                    col3.metric(
                        "Rows Removed",
                        len(old_df) - len(result)
                    )

                    st.dataframe(result, use_container_width=True)

        else:

            st.info("No suitable numerical columns available.")

        st.divider()

        # FINAL CLEANING SUMMARY

        st.subheader("Final Cleaning Summary")

        cleaned = st.session_state.df

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Original Rows", len(original))
        col2.metric("Current Rows", len(cleaned))

        col3.metric(
            "Missing Values",
            int(cleaned.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(cleaned.duplicated().sum())
        )

        st.subheader("Cleaned Dataset")

        st.dataframe(
            cleaned,
            use_container_width=True
        )

        if st.button("Reset Dataset"):

            st.session_state.df = st.session_state.original_df.copy()

            st.success("Dataset reset successfully!")

            st.rerun()


    # =========================
    # EDA
    # =========================

    elif menu == "EDA":

        st.header("Exploratory Data Analysis")

        st.subheader("Descriptive Statistics")
        st.dataframe(descriptive_statistics(df))

        st.subheader("Numerical Statistics")
        st.dataframe(numerical_statistics(df))

        st.divider()

        st.subheader("Frequency Distribution")

        column = st.selectbox("Choose column", df.columns)

        st.dataframe(
            frequency_distribution(df, column)
        )

        st.divider()

        st.subheader("Group By Analysis")

        group_column = st.selectbox(
            "Group column",
            df.columns,
            key="group_column"
        )

        target_column = st.selectbox(
            "Target column",
            df.columns,
            key="target_column"
        )

        operation = st.selectbox(
            "Aggregation",
            ["mean", "sum", "count", "min", "max", "median"]
        )

        if st.button("Run Group By"):

            try:

                result = group_by_analysis(
                    df,
                    group_column,
                    target_column,
                    operation
                )

                st.dataframe(result)

            except Exception as e:
                st.error(str(e))

        st.divider()

        st.subheader("Correlation Matrix")
        st.dataframe(correlation_matrix(df))

        st.subheader("Analyze Relationship")

        col1 = st.selectbox(
            "First column",
            df.columns,
            key="rel1"
        )

        col2 = st.selectbox(
            "Second column",
            df.columns,
            key="rel2"
        )

        if st.button("Analyze Relationship"):

            try:

                st.dataframe(
                    analyze_relationship(df, col1, col2)
                )

            except Exception as e:
                st.error(str(e))


    # =========================
    # VISUALIZATION
    # =========================

    elif menu == "Visualization":

        st.header("Data Visualization")

        chart = st.selectbox(
            "Choose chart",
            [
                "Histogram",
                "Bar Chart",
                "Pie Chart",
                "Box Plot",
                "Scatter Plot",
                "Line Chart",
                "Correlation Heatmap"
            ]
        )

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if chart == "Histogram":

            if numeric_columns:

                column = st.selectbox(
                    "Column",
                    numeric_columns
                )

                if st.button("Create Chart"):

                    st.plotly_chart(
                        create_histogram(df, column),
                        use_container_width=True
                    )

            else:
                st.warning("No numerical columns available.")

        elif chart in ["Bar Chart", "Pie Chart"]:

            column = st.selectbox("Column", df.columns)

            if st.button("Create Chart"):

                if chart == "Bar Chart":
                    fig = create_bar_chart(df, column)
                else:
                    fig = create_pie_chart(df, column)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        elif chart == "Box Plot":

            if numeric_columns:

                column = st.selectbox(
                    "Column",
                    numeric_columns
                )

                if st.button("Create Chart"):

                    st.plotly_chart(
                        create_box_plot(df, column),
                        use_container_width=True
                    )

            else:
                st.warning("No numerical columns available.")

        elif chart in ["Scatter Plot", "Line Chart"]:

            if len(numeric_columns) >= 2:

                x = st.selectbox("X Axis", numeric_columns)

                y = st.selectbox(
                    "Y Axis",
                    numeric_columns,
                    index=1
                )

                if st.button("Create Chart"):

                    if chart == "Scatter Plot":

                        fig = create_scatter_plot(df, x, y)

                    else:

                        fig = create_line_chart(df, x, y)

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            else:
                st.warning(
                    "At least two numerical columns are required."
                )

        elif chart == "Correlation Heatmap":

            if st.button("Create Chart"):

                try:

                    st.plotly_chart(
                        create_correlation_heatmap(df),
                        use_container_width=True
                    )

                except Exception as e:
                    st.error(str(e))


    # =========================
    # DATA PREPROCESSING
    # =========================

    elif menu == "Data Preprocessing":

        st.header("Data Preprocessing")

        categorical_columns = df.select_dtypes(
            exclude="number"
        ).columns.tolist()

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        st.subheader("Label Encoding")

        columns = st.multiselect(
            "Select categorical columns",
            categorical_columns,
            key="label_columns"
        )

        if st.button("Apply Label Encoding"):

            try:

                result, _ = label_encode(df, columns)

                st.session_state.df = result

                st.success("Label Encoding completed!")

                st.dataframe(result)

            except Exception as e:
                st.error(str(e))

        st.divider()

        st.subheader("One Hot Encoding")

        columns = st.multiselect(
            "Select columns",
            categorical_columns,
            key="onehot_columns"
        )

        if st.button("Apply One Hot Encoding"):

            try:

                result = one_hot_encode(df, columns)

                st.session_state.df = result

                st.success("One Hot Encoding completed!")

                st.dataframe(result)

            except Exception as e:
                st.error(str(e))

        st.divider()

        st.subheader("Feature Scaling")

        columns = st.multiselect(
            "Select numerical columns",
            numeric_columns,
            key="scaling_columns"
        )

        method = st.selectbox(
            "Scaling Method",
            ["StandardScaler", "MinMaxScaler"]
        )

        if st.button("Apply Scaling"):

            try:

                if method == "StandardScaler":

                    result, _ = standard_scale(df, columns)

                else:

                    result, _ = minmax_scale(df, columns)

                st.session_state.df = result

                st.success("Scaling completed!")

                st.dataframe(result)

            except Exception as e:
                st.error(str(e))


    # =========================
    # EXPORT & DOWNLOAD
    # =========================

    elif menu == "Export & Download":

        st.header("Export & Download")

        st.subheader("Download Dataset")

        st.download_button(
            "Download CSV",
            data=export_csv(df),
            file_name="cleaned_data.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Excel",
            data=export_excel(df),
            file_name="cleaned_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()

        st.subheader("Download Analysis Report")

        st.download_button(
            "Download Report",
            data=export_report(df),
            file_name="analysis_report.txt",
            mime="text/plain"
        )


except Exception as e:

    st.error(f"An error occurred: {e}")