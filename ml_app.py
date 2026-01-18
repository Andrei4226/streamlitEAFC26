import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, mean_absolute_error,
                             mean_squared_error, r2_score)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, \
    GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier


def run_ml_app(df):
    st.header("ML Module: Training & Evaluation")

    target_col = st.selectbox("1. Select Target Column", df.columns, index=len(df.columns) - 1)
    feature_cols = st.multiselect("2. Select Features", [c for c in df.columns if c != target_col])

    if not feature_cols:
        st.warning("Please select features to start.")
        return

    is_regression = pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 15
    problem_type = "Regression" if is_regression else "Classification"
    st.info(f"Detected Problem Type: **{problem_type}**")

    st.subheader("3. Preprocessing Setup")
    col1, col2 = st.columns(2)
    with col1:
        impute_num = st.selectbox("Numeric Imputation", ["mean", "median", "most_frequent"])
        scale_type = st.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "None"])
    with col2:
        impute_cat = st.selectbox("Categorical Imputation", ["most_frequent", "constant"])

    st.subheader("4. Train/Test Split")
    c3, c4 = st.columns(2)
    test_size = c3.slider("Test Size (%)", 10, 50, 20) / 100.0
    rand_state = c4.number_input("Random State", value=42)

    st.subheader("5. Model Selection & Hyperparameters")

    if is_regression:
        available_models = ["Linear Regression", "Ridge", "Lasso", "Random Forest Regressor", "SVR",
                            "Gradient Boosting Regressor"]
    else:
        available_models = ["Logistic Regression", "Random Forest Classifier", "SVC", "KNN",
                            "Gradient Boosting Classifier"]

    selected_model_names = st.multiselect("Select at least 3 models for comparison", available_models)

    model_configs = {}
    for name in selected_model_names:
        with st.expander(f"Params for {name}"):
            if "Random Forest" in name:
                n_est = st.slider(f"n_estimators ({name})", 10, 200, 100)
                max_d = st.slider(f"max_depth ({name})", 2, 20, 10)
                model_configs[name] = {"n_estimators": n_est, "max_depth": max_d}
            elif "SVC" in name or "SVR" in name:
                c_val = st.number_input(f"C ({name})", 0.01, 10.0, 1.0)
                model_configs[name] = {"C": c_val}
            elif "KNN" in name:
                k = st.slider("n_neighbors", 1, 20, 5)
                model_configs[name] = {"n_neighbors": k}
            elif "Gradient Boosting" in name:
                lr = st.number_input(f"Learning Rate ({name})", 0.01, 1.0, 0.1)
                n_est = st.slider(f"n_estimators ({name})", 50, 300, 100)
                model_configs[name] = {"learning_rate": lr, "n_estimators": n_est}
            elif name in ["Ridge", "Lasso"]:
                alpha = st.number_input(f"Alpha ({name})", 0.01, 10.0, 1.0)
                model_configs[name] = {"alpha": alpha}
            else:
                model_configs[name] = {}

    if st.button("Train Models"):
        x = df[feature_cols]
        y = df[target_col]

        if not is_regression and y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y)

        num_cols = x.select_dtypes(include=np.number).columns
        cat_cols = x.select_dtypes(exclude=np.number).columns

        num_pipe = [('imputer', SimpleImputer(strategy=impute_num))]
        if scale_type != "None":
            num_pipe.append(('scaler', StandardScaler() if scale_type == "StandardScaler" else MinMaxScaler()))

        preprocessor = ColumnTransformer([
            ('num', Pipeline(num_pipe), num_cols),
            ('cat',
             Pipeline([('imp', SimpleImputer(strategy=impute_cat)), ('ohe', OneHotEncoder(handle_unknown='ignore'))]),
             cat_cols)
        ])

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=rand_state)

        results = []
        for name in selected_model_names:
            params = model_configs[name]
            if name == "Linear Regression":
                model = LinearRegression()
            elif name == "Ridge":
                model = Ridge(**params)
            elif name == "Lasso":
                model = Lasso(**params)
            elif name == "Random Forest Regressor":
                model = RandomForestRegressor(**params, random_state=rand_state)
            elif name == "Random Forest Classifier":
                model = RandomForestClassifier(**params, random_state=rand_state)
            elif name == "SVR":
                model = SVR(**params)
            elif name == "SVC":
                model = SVC(**params, probability=True, random_state=rand_state)
            elif name == "KNN":
                model = KNeighborsClassifier(**params)
            elif name == "Gradient Boosting Classifier":
                model = GradientBoostingClassifier(**params, random_state=rand_state)
            elif name == "Gradient Boosting Regressor":
                model = GradientBoostingRegressor(**params, random_state=rand_state)

            pipe = Pipeline([('pre', preprocessor), ('mdl', model)])
            pipe.fit(x_train, y_train)
            y_pred = pipe.predict(x_test)

            res = {"Model": name}
            if not is_regression:
                res["Accuracy"] = accuracy_score(y_test, y_pred)
                res["Precision"] = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                res["Recall"] = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                res["F1"] = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                try:
                    y_proba = pipe.predict_proba(x_test)
                    res["ROC-AUC"] = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
                except:
                    res["ROC-AUC"] = 0.0
            else:
                res["MAE"] = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                res["MSE"] = mse
                res["RMSE"] = np.sqrt(mse)
                res["R2"] = r2_score(y_test, y_pred)

            results.append(res)

            with st.expander(f"Visuals for {name}"):
                if not is_regression:
                    fig, ax = plt.subplots()
                    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
                    st.pyplot(fig)
                else:
                    fig, ax = plt.subplots()
                    plt.scatter(y_test, y_pred, alpha=0.5)
                    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
                    st.pyplot(fig)

        st.subheader("6. Comparison Table")
        res_df = pd.DataFrame(results).set_index("Model")

        metric_cols = [c for c in res_df.columns]
        best_metric = st.selectbox("Highlight best model based on:", metric_cols)

        if best_metric in ["MAE", "MSE", "RMSE"]:
            st.dataframe(res_df.style.highlight_min(subset=[best_metric], color='lightgreen'))
        else:
            st.dataframe(res_df.style.highlight_max(subset=[best_metric], color='lightgreen'))