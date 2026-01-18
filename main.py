import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import plotly.express as px
from scipy.stats import pearsonr
import ml_app

st.set_page_config(
    page_title="My App Streamlit EAFC26",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("My app in Streamlit about EA players!")
st.markdown("Format")

FILE_NAME = "dataIN/EAFC26.csv"


# loading data with catching
@st.cache_data
def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
        numeric_cols_to_check = ['OVR', 'PAC', 'SHO', 'PAS', 'DRI', 'DEF', 'PHY']
        for col in numeric_cols_to_check:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df
    except FileNotFoundError:
        st.error(f"Error: The '{file_path}' file is not found.")
        return pd.DataFrame()
    except Exception as e:
        st.exception(f"Error at read file: {e}")
        return pd.DataFrame()


# option 1
def option_1(df):
    st.header("Option 1")
    # 1 and 2: File Upload and Validation
    if df.empty:
        st.stop()
    # 3. Display confirmation message:
    st.success(f"The '{FILE_NAME}' file was read with successfully!")

    # 4. Display the first 10 rows of the dataset
    st.subheader("First 10 rows: ")
    st.dataframe(df.head(10))

    # filter
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    st.sidebar.header("Dataset Filters")
    df_filtered = df.copy()

    # 5, create sliders and filtering numeric columns
    st.sidebar.subheader("Numeric Column Filtering (Sliders)")

    key_numeric_cols = ['OVR', 'PAC', 'SHO', 'PAS', 'DRI', 'DEF', 'PHY']

    for col in key_numeric_cols:
        if col in numeric_cols:
            valid_data = df[col].dropna()
            if not valid_data.empty:
                min_val = valid_data.min()
                max_val = valid_data.max()

                selected_range = st.sidebar.slider(
                    f"Filter: {col}",
                    float(min_val),
                    float(max_val),
                    (float(min_val), float(max_val)),
                    key=f"slider_{col}"
                )

                # Apply filter to the DataFrame
                df_filtered = df_filtered[
                    (df_filtered[col] >= selected_range[0]) &
                    (df_filtered[col] <= selected_range[1])
                    ]
    # 6. Create multiset for filtering categorical columns

    st.sidebar.subheader("Categorical Column Filtering")
    key_categorical_cols = ['Position', 'Nation', 'League']
    for col in key_categorical_cols:
        if col in categorical_cols:
            all_options = df[col].astype(str).unique().tolist()
            all_options.sort()

            selected_options = st.sidebar.multiselect(
                f"Select for: {col}",
                all_options,
                default=all_options,
                key=f"multiselect_{col}"
            )

            df_filtered = df_filtered[df_filtered[col].astype(str).isin(selected_options)]

        # 7. Display row count before and after filtering
        st.subheader("Filtering Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Rows before filtering",
                value=len(df)
            )

        with col2:
            num_rows_after = len(df_filtered)
            st.metric(
                label="Rows after filtering",
                value=num_rows_after,
                delta=f"Reduction: {len(df) - num_rows_after} rows" if num_rows_after < len(
                    df) else "No filtering applied"
            )

        # 8. Display filtered DataFrame
        st.subheader("Filtered Table")
        st.dataframe(df_filtered)

        if num_rows_after == 0:
            st.warning("No rows match the filtering criteria.")

        st.markdown("---")


def option_2(df):
    st.header("Option 2: Data Exploration and Missing Values")

    # 1. Show number of rows and columns
    st.subheader("Dataset Dimensions")
    st.metric(label="Number of Rows", value=df.shape[0])
    st.metric(label="Number of Columns", value=df.shape[1])
    st.markdown("---")

    # 2. Show types of data for each column
    st.subheader("Data Types per Column")
    dtypes_df = pd.DataFrame(df.dtypes, columns=['Data Type'])
    st.dataframe(dtypes_df)

    st.markdown("---")

    # 3 and 4. Identify and Calculate the percent values
    st.subheader("Missing Values Analysis")

    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]

    if missing_data.empty:
        st.success("No values in dataset")
    else:
        missing_percentage = (missing_data / len(df)) * 100

        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing Percentage': missing_percentage.values
        }).sort_values(by='Missing Count', ascending=False)

        st.dataframe(missing_df, hide_index=True)

        # 5. create graphic
        st.subheader("Visualization of Missing Values Percentage")

        plot_df = missing_df[missing_df['Missing Percentage'] > 0.1]

        if not plot_df.empty:
            chart = alt.Chart(plot_df).mark_bar().encode(
                x=alt.X('Missing Percentage', axis=alt.Axis(format='.1f', title='Missing Percentage (%)')),
                y=alt.Y('Column', sort='-x', title='Column'),
                tooltip=['Column', 'Missing Count', alt.Tooltip('Missing Percentage', format='.2f')]
            ).properties(
                title='Percent Missed Values of Column'
            ).interactive()

            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Miss value are under the 0.1% threshold")

    st.markdown("---")

    # 6. Descriptive statistics
    st.subheader("Descriptive Statistics:")

    numeric_df = df.select_dtypes(include=[np.number])
    median_df = numeric_df.median().rename('median')
    stats_df = numeric_df.describe().T
    stats_df['median'] = median_df
    cols = stats_df.columns.tolist()
    cols.insert(cols.index('std'), cols.pop(cols.index('median')))
    stats_df = stats_df[cols]

    st.dataframe(stats_df)

    st.markdown("---")


def option_3(df):
    st.header("Option 3: Histograms and Box Plots")
    # 1. Select a numeric column by user
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox(
        "Select a numeric column:",
        numeric_cols
    )
    if selected_col:
        data_col = df[selected_col].dropna()

        if data_col.empty:
            st.warning(f"The column '{selected_col}' not contains valid values.")
            return

        # 2 and 3: Histogram with slider
        st.subheader(f"Histogram: {selected_col}")

        num_bins = st.slider(
            "Select number of Bins for histogram:",
            min_value=10,
            max_value=100,
            value=30,
            step=10,
            key=f"bins_slider_{selected_col}"
        )

        fig_hist = px.histogram(
            data_col,
            x=selected_col,
            nbins=num_bins,
            title=f"Distribution {selected_col} (Bins: {num_bins})",
            template="plotly_white"
        )
        fig_hist.update_layout(
            bargap=0.1,
            xaxis_title=selected_col,
            yaxis_title="Frequency"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.markdown("---")

        # 4. Create box plot for the same column
        st.subheader(f"Box Plot for: {selected_col}")

        # Create Box Plot cu Plotly
        fig_box = px.box(
            data_col,
            y=selected_col,
            title=f"Box Plot {selected_col}",
            template="plotly_white",
            orientation='v'
        )
        fig_box.update_layout(
            yaxis_title=selected_col
        )
        st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("---")

        # 5. Show statistics
        st.subheader("Statistics:")

        mean_val = data_col.mean()
        median_val = data_col.median()
        std_val = data_col.std()

        col_m, col_md, col_s = st.columns(3)

        with col_m:
            st.metric(label=f"Mean ({selected_col})", value=f"{mean_val:.2f}")

        with col_md:
            st.metric(label=f"Median ({selected_col})", value=f"{median_val:.2f}")

        with col_s:
            st.metric(label=f"Standard deviation ({selected_col})", value=f"{std_val:.2f}")

    st.markdown("---")


def option_4(df):
    st.header("Option 4: Unvalidated Categorical Analysis")
    # 1. Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if not categorical_cols:
        st.warning("Not exist columns of type 'object' in dataset")
        return

    # 2. Select categorical column by user
    selected_col = st.selectbox(
        "Select a categorical column",
        categorical_cols
    )

    if selected_col:
        st.subheader(f"Frequency Analysis for: {selected_col}")

        data_col = df[selected_col].dropna().astype(str)

        if data_col.empty:
            st.warning(f"Column '{selected_col}' not contains valid data")
            return

        # 3. Table with absolute frequencies and percentage

        abs_freq = data_col.value_counts().rename('Absolute Frequency')
        rel_freq = data_col.value_counts(normalize=True).mul(100).rename('Percentage (%)')

        freq_df = pd.concat([abs_freq, rel_freq], axis=1)
        freq_df.index.name = selected_col

        st.dataframe(freq_df, use_container_width=True)

        st.markdown("---")

        # 4. bar chart
        st.subheader(f"Count plot for : {selected_col}")

        plot_df = freq_df.reset_index()

        chart = alt.Chart(plot_df).mark_bar().encode(
            x=alt.X('Absolute Frequency', title='Absolute Frequency'),
            y=alt.Y(selected_col, sort=alt.EncodingSortField(field="Absolute Frequency", order="descending"),
                    title=selected_col),
            tooltip=[selected_col, 'Absolute Frequency', alt.Tooltip('Percentage (%)', format='.2f')]
        ).properties(
            title=f"Frequency distribution for {selected_col}"
        ).interactive()

        st.altair_chart(chart, use_container_width=True)

    st.markdown("---")


def find_iqr_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = series[(series < lower_bound) | (series > upper_bound)]

    return len(outliers)


def option_5(df):
    st.header("Option 5: Multivariate Analysis and Outlier Detection")

    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    numeric_cols = numeric_df.columns.tolist()

    if not numeric_cols:
        st.warning("No valid numeric columns found")
        return

    st.subheader("Correlation Matrix (Numeric Columns)")

    # 1. Calculation of correlation matrix
    corr_matrix = numeric_df.corr().round(2)

    # 2. Create heatmap for viewing correlation
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Correlation Matrix (Heatmap)",
        color_continuous_scale=px.colors.diverging.RdBu,
        range_color=[-1, 1]
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("---")

    st.subheader("Bivariate Analysis")

    col_x, col_y = st.columns(2)

    with col_x:
        var_x = st.selectbox(
            "Select Variable X (Horizontal):",
            numeric_cols,
            index=0
        )

    with col_y:
        default_index_y = 1 if len(numeric_cols) > 1 else 0
        var_y = st.selectbox(
            "Select Variable Y (Vertical):",
            numeric_cols,
            index=default_index_y
        )

    if var_x and var_y and var_x != var_y:

        scatter_data = df[[var_x, var_y]].dropna()

        if not scatter_data.empty:
            # 5. Calculate and display Pearson correlation coefficient
            corr_coef, p_value = pearsonr(scatter_data[var_x], scatter_data[var_y])

            st.info(
                f"Pearson Correlation Coefficient between **{var_x}** and **{var_y}**: **{corr_coef:.4f}** (P-value: {p_value:.4f})")

            # 4. Create scatter plot
            fig_scatter = px.scatter(
                scatter_data,
                x=var_x,
                y=var_y,
                title=f"Scatter Plot: {var_x} vs {var_y}",
                template="plotly_white",
                opacity=0.6,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.warning("No common non missing rows exist for the selected variables")

    elif var_x == var_y:
        st.warning("Please select two different variables")

    st.markdown("---")

    st.subheader("Outlier Detection (IQR Method: 1.5 * IQR)")

    outlier_results = []

    for col in numeric_cols:
        data_col = df[col].dropna()
        if data_col.empty:
            continue

        # 6. Use IQR method to detect outliers
        num_outliers = find_iqr_outliers(data_col)

        # 7. Display number and percentage of outliers per column
        outlier_percent = (num_outliers / len(data_col)) * 100 if len(data_col) > 0 else 0

        outlier_results.append({
            'Column': col,
            'Number of outliers': num_outliers,
            'Outliers Percentage (%)': f'{outlier_percent:.2f}%',
            'Total valid values': len(data_col)
        })

    outlier_df = pd.DataFrame(outlier_results).sort_values(by='Number of outliers', ascending=False)
    st.dataframe(outlier_df, use_container_width=True)

    # 8. Outlier visualization on the chart
    st.info(
        "The outliers for each numerical column are visualized as individual points"
    )

    st.markdown("---")


def main():
    st.sidebar.title("Navigation")
    selected_option = st.sidebar.radio(
        "Select Option",
        ("OPTION 1", "OPTION 2", "OPTION 3", "OPTION 4", "OPTION 5", "OPTION 6: Machine Learning")
    )

    data_df = load_data(FILE_NAME)

    if data_df.empty:
        return

    if selected_option == "OPTION 1":
        option_1(data_df)
    elif selected_option == "OPTION 2":
        option_2(data_df)
    elif selected_option == "OPTION 3":
        option_3(data_df)
    elif selected_option == "OPTION 4":
        option_4(data_df)
    elif selected_option == "OPTION 5":
        option_5(data_df)
    elif selected_option == "OPTION 6: Machine Learning":
        ml_app.run_ml_app(data_df)


if __name__ == "__main__":
    main()
