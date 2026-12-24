import streamlit as st
from data_upload import load_data, get_dataset_info

st.title("Data Upload Test")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file:
    df = load_data(uploaded_file)
    info = get_dataset_info(df)

    st.write("Dataset Shape:", info["shape"])
    st.write("Columns:", info["columns"])
    st.write("Data Types:", info["data_types"])
    st.write("Numerical Columns:", info["numerical_columns"])
    st.write("Categorical Columns:", info["categorical_columns"])

    st.subheader("First Rows")
    st.dataframe(info["first_rows"])

    st.subheader("Last Rows")
    st.dataframe(info["last_rows"])

    st.subheader("Statistics")
    st.dataframe(info["statistics"])