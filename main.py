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


st.set_page_config(
    page_title="Automated Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Automated Data Analysis & Visualization Platform")
st.write("Upload, clean, analyze and visualize your dataset.")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Please upload a dataset to get started.")
    st.stop()

try:
    df = load_data(uploaded_file)

    if "uploaded_name" not in st.session_state or st.session_state.uploaded_name != uploaded_file.name:
        st.session_state.df = df.copy()
        st.session_state.uploaded_name = uploaded_file.name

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

    if menu == "Dashboard":
        st.header("Dashboard")

        info = get_dataset_info(df)

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.subheader("Column Information")
        st.write(info["data_types"])
        st.write("Numerical Columns:", info["numerical_columns"])
        st.write("Categorical Columns:", info["categorical_columns"])

    elif menu == "Data Explorer":
        st.header("Data Explorer")

        st.subheader("First Rows")
        st.dataframe(df.head())

        st.subheader("Last Rows")
        st.dataframe(df.tail())

        st.subheader("Dataset Information")
        st.write("Shape:", df.shape)
        st.write("Columns:", df.columns.tolist())
        st.write("Data Types:")
        st.write(df.dtypes.astype(str))

        st.subheader("Descriptive Statistics")
        st.dataframe(descriptive_statistics(df))

    elif menu == "Data Cleaning":
        st.header("Data Cleaning")

        st.subheader("Missing Values")

        columns = st.multiselect(
            "Select columns",
            df.columns.tolist(),
            default=df.columns.tolist()
        )

        strategy = st.selectbox(
            "Missing Values Strategy",
            ["mean", "median", "mode", "drop", "constant"]
        )

        fill_value = None
        if strategy == "constant":
            fill_value = st.text_input("Replacement value")

        if st.button("Handle Missing Values"):
            try:
                st.session_state.df = handle_missing_values(
                    df, strategy, columns, fill_value
                )
                st.success("Missing values handled successfully.")
                st.dataframe(st.session_state.df)
            except Exception as e:
                st.error(str(e))

        st.divider()
        st.subheader("Remove Duplicates")

        st.write("Duplicate rows:", int(df.duplicated().sum()))

        if st.button("Remove Duplicates"):
            st.session_state.df = remove_duplicates(df)
            st.success("Duplicates removed.")
            st.dataframe(st.session_state.df)

        st.divider()
        st.subheader("Convert Data Types")

        column = st.selectbox("Select column", df.columns)
        data_type = st.selectbox(
            "New data type",
            ["numeric", "string", "datetime", "category"]
        )

        if st.button("Convert Data Type"):
            try:
                st.session_state.df = convert_data_types(
                    df, {column: data_type}
                )
                st.success("Data type converted.")
                st.dataframe(st.session_state.df)
            except Exception as e:
                st.error(str(e))

        st.divider()
        st.subheader("Outliers Detection")

        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        if numeric_columns:
            selected = st.multiselect(
                "Select numerical columns",
                numeric_columns,
                default=numeric_columns
            )

            if st.button("Detect Outliers"):
                result = detect_outliers_iqr(df, selected)
                for col, indexes in result.items():
                    st.write(f"{col}: {len(indexes)} outliers")

            if st.button("Remove Outliers"):
                st.session_state.df = remove_outliers_iqr(df, selected)
                st.success("Outliers removed.")
                st.dataframe(st.session_state.df)
        else:
            st.info("No numerical columns available.")

    elif menu == "EDA":
        st.header("Exploratory Data Analysis")

        st.subheader("Descriptive Statistics")
        st.dataframe(descriptive_statistics(df))

        st.subheader("Numerical Statistics")
        st.dataframe(numerical_statistics(df))

        st.divider()
        st.subheader("Frequency Distribution")

        column = st.selectbox("Choose column", df.columns)
        st.dataframe(frequency_distribution(df, column))

        st.divider()
        st.subheader("Group By Analysis")

        group_column = st.selectbox(
            "Group column", df.columns, key="group_column"
        )
        target_column = st.selectbox(
            "Target column", df.columns, key="target_column"
        )
        operation = st.selectbox(
            "Aggregation",
            ["mean", "sum", "count", "min", "max", "median"]
        )

        if st.button("Run Group By"):
            try:
                result = group_by_analysis(
                    df, group_column, target_column, operation
                )
                st.dataframe(result)
            except Exception as e:
                st.error(str(e))

        st.divider()
        st.subheader("Correlation Matrix")
        st.dataframe(correlation_matrix(df))

        st.subheader("Analyze Relationship")

        col1 = st.selectbox("First column", df.columns, key="rel1")
        col2 = st.selectbox("Second column", df.columns, key="rel2")

        if st.button("Analyze Relationship"):
            st.dataframe(analyze_relationship(df, col1, col2))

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

        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        if chart == "Histogram":
            if numeric_columns:
                column = st.selectbox("Column", numeric_columns)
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
                st.plotly_chart(fig, use_container_width=True)

        elif chart == "Box Plot":
            if numeric_columns:
                column = st.selectbox("Column", numeric_columns)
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
                    index=1 if len(numeric_columns) > 1 else 0
                )

                if st.button("Create Chart"):
                    if chart == "Scatter Plot":
                        fig = create_scatter_plot(df, x, y)
                    else:
                        fig = create_line_chart(df, x, y)

                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("At least two numerical columns are required.")

        elif chart == "Correlation Heatmap":
            if st.button("Create Chart"):
                try:
                    st.plotly_chart(
                        create_correlation_heatmap(df),
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(str(e))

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
                st.success("Label Encoding completed.")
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
                st.success("One Hot Encoding completed.")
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
                st.success("Scaling completed.")
                st.dataframe(result)
            except Exception as e:
                st.error(str(e))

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