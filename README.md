# ⚽ Streamlit EAFC26 Player Analysis

An interactive dashboard built with **Streamlit** to analyze and visualize EA Sports FC 26 player data.

## 🚀 How to Run

To run the application, execute the following command in your terminal:

```bash
streamlit run main.py
```

# ⚽ Player Analytics Dashboard – Key Features

## 🔎 Dynamic Filtering
- Filter players by **numeric statistics** (OVR, PAC, SHO, etc.) using **interactive sliders**
- Filter by **categorical attributes** using **multi-select controls**:
  - Position
  - Nation
  - League

## 🩺 Data Health Check
- Overview of **dataset dimensions** (rows & columns)
- Display of **data types** for each feature
- **Missing value analysis**, visualized with **Altair charts**

## 📊 Distribution Analysis
- **Interactive histograms** for numerical attributes  
  - Adjustable number of bins
- **Box plots** to analyze spread, skewness, and outliers

## 🧮 Categorical Insights
- **Frequency tables** for categorical features
- **Percentage breakdowns** for better comparison
- **Bar chart visualizations** to support tabular data

## 📈 Advanced Analytics
- **Correlation heatmaps** for numerical attributes

## 🛠️ Technologies Used

- **Streamlit**  
  User interface and interactive web application framework.

- **Pandas** & **NumPy**  
  Data loading, cleaning, and manipulation.

- **Plotly** & **Altair**  
  Interactive and statistical data visualizations.

- **SciPy**  
  Statistical computations and analytical methods.
- **Pearson correlation coefficients**
- **Outlier detection** using the **1.5 × IQR method**
