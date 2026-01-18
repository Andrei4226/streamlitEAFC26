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

## 🤖 ML Training & Evaluation

The application now includes a dedicated Machine Learning module that allows users to train, evaluate, and compare multiple ML models directly from the UI.

### Key Capabilities
- Select target variable and input features dynamically
- Automatic detection of **Regression** vs **Classification** problems
- Configurable train/test split and random state
- End-to-end preprocessing using **scikit-learn Pipelines**:
  - **Numeric:** imputation & scaling
  - **Categorical:** imputation & one-hot encoding
- Train and compare multiple models on the same pipeline:
  - **Regression:** Linear, Ridge, Lasso, Random Forest, SVR, Gradient Boosting
  - **Classification:** Random Forest, SVC, KNN, Gradient Boosting
- Interactive model comparison table with automatic highlighting of the best model
- Visual evaluation:
  - **Regression:** Actual vs Predicted plots
  - **Classification:** Confusion Matrix

### 🧪 Evaluation Metrics
- **Regression:** MAE, MSE, RMSE, R²
- **Classification:** Accuracy, Precision, Recall, F1, ROC-AUC
