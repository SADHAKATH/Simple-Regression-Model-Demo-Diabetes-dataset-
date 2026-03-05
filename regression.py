# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="Simple Regression Demo",
                    layout="wide")

st.title("Simple Regression Model Demo (Diabetes dataset)")
st.write("""
This app trains a regression model on 
the sklearn `diabetes` dataset and lets you
change feature values to produce predictions 
        in real time.
""")

@st.cache_data #streamlit decorator to avoid re-run data
def load_data():
    data = load_diabetes(as_frame=True)
    df = data.frame.copy()  
    # dataframe includes target named 'target'
    # rename target column for clarity
    df = df.rename(columns={"target": "disease_progression"})
    feature_names = list(df.columns)
    feature_names.remove("disease_progression")
    return df, feature_names, data.DESCR

df, feature_names, dataset_desc = load_data()

'''
@st.cache_data caches the return value of the decorated 
function so Streamlit does not re-run (and re-load) 
that function every time the app reruns.

'''
# Sidebar: model selection and training controls
st.sidebar.header("Model & Training")
model_type = st.sidebar.selectbox("Choose model", 
                ("Linear Regression", "Random Forest"))
test_size = st.sidebar.slider("Test set size (%)", 
                              10, 50, 25) / 100.0
random_state = st.sidebar.number_input("Random state "
"(int)", value=42, step=1)

# RF hyperparams
n_estimators = st.sidebar.slider("RF: n_estimators",
                                  10, 500, 100)
max_depth = st.sidebar.slider("RF: max_depth (0 = None)", 
                              0, 50, 0)

# Prepare data
X = df[feature_names]
y = df["disease_progression"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(
        random_state)
)

# Train model
if model_type == "Linear Regression":
    model = LinearRegression()
else:
    rf_max_depth = None if max_depth == 0 else int(
        max_depth)
    model = RandomForestRegressor(n_estimators=int(
        n_estimators), max_depth=rf_max_depth, 
        random_state=int(random_state))

model.fit(X_train, y_train)

'''
Linear Regression — fast, interpretable, assumes linear relationship.

Random Forest — non-linear, ensemble-based, handles complex patterns.
random_state ensures reproducible splits and results 
(same split / RF randomness across runs)

'''

# Evaluate model
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

mse_train = mean_squared_error(y_train, y_pred_train)
mse_test = mean_squared_error(y_test, y_pred_test)
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

st.subheader("Model performance")
col1, col2 = st.columns(2)
with col1:
    st.metric("Train MSE", f"{mse_train:.2f}")
    st.metric("Train R²", f"{r2_train:.3f}")
with col2:
    st.metric("Test MSE", f"{mse_test:.2f}")
    st.metric("Test R²", f"{r2_test:.3f}")

# Plot: true vs predicted on test set
st.subheader("True vs Predicted (Test set)")
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(y_test, y_pred_test, alpha=0.7)
ax.plot([y_test.min(), y_test.max()], 
        [y_test.min(), y_test.max()], linestyle="--")
ax.set_xlabel("True target")
ax.set_ylabel("Predicted target")
ax.set_title("True vs Predicted")
st.pyplot(fig)
'''
A scatter plot of actual target values (y_test) 
on the x-axis vs model predictions (y_pred_test) 
on the y-axis.

How to interpret:

1. Points that lie close to the diagonal line: 
predicted ≈ true (good).

2.Points above the line: 
model over-predicted (pred > true).

3.Points below line: 
model under-predicted (pred < true).

The spread away from the line gives a visual feel 
for prediction error and 
bias (systematic over/under prediction).

'''
# Inputs for prediction
st.sidebar.header("Input features for prediction")
st.sidebar.write("Set feature values (sliders are " \
"scaled to training data range).")

# create sliders for each feature in the sidebar. We'll display them in two columns for compactness.
input_vals = {}
cols = st.sidebar.columns(2)
for i, feat in enumerate(feature_names):
    col = cols[i % 2]
    col.write(f"**{feat}**")
    # Use observed min/max for slider bounds
    f_min = float(X[feat].min())
    f_max = float(X[feat].max())
    f_mean = float(X[feat].mean())
    # Allow small margin beyond min/max for user flexibility
    margin = (f_max - f_min) * 0.05
    slider_min = f_min - margin
    slider_max = f_max + margin
    value = col.slider(
        label="",
        min_value=float(round(slider_min, 4)),
        max_value=float(round(slider_max, 4)),
        value=float(round(f_mean, 4)),
        step=float(round((slider_max - slider_min) / 100.0, 6))
    )
    input_vals[feat] = value

# Prepare input array and predict
input_df = pd.DataFrame([input_vals])[feature_names]  # ensure column order
prediction = model.predict(input_df)[0]

st.subheader("Prediction from your inputs")
st.write(f"Predicted disease progression (target): **{prediction:.2f}**")

# Optionally show model coefficients (for linear regression)
if model_type == "Linear Regression":
    st.subheader("Model coefficients (Linear Regression)")
    coeffs = pd.Series(model.coef_, index=feature_names).sort_values(key=abs, ascending=False)
    st.dataframe(coeffs.map(lambda v: round(v, 4)).to_frame("coefficient"))

# Show a bit of data so user can inspect
with st.expander("Show sample of dataset (first 10 rows)"):
    st.dataframe(df.head(10))

st.write("---")
st.caption("To run: `streamlit run app.py`  —  This app uses sklearn's diabetes dataset.")
