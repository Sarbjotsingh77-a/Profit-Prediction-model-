import argparse
import warnings
warnings.filterwarnings("ignore")

from datetime import timedelta
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import gradio as gr
import zipfile
import io
from xgboost import XGBRegressor

# Prophet import
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


# ---------------- Helpers ---------------- #

def read_dataset(file):
    # Handle ZIP file upload from Gradio
    if hasattr(file, "name") and str(file.name).endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(file.read())) as zip_ref:
            files = [f for f in zip_ref.namelist() if f.endswith(('.csv', '.xlsx'))]
            if not files:
                raise ValueError("No CSV/XLSX file found in ZIP.")
            first_file = files[0]
            with zip_ref.open(first_file) as f:
                if first_file.endswith(".csv"):
                    df = pd.read_csv(f)
                else:
                    df = pd.read_excel(f)
    else:
        if str(file).endswith(".csv"):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Detect profit column
    profit_candidates = [c for c in df.columns if any(k in c for k in ["profit", "target", "revenue", "income", "outcome"])]
    if not profit_candidates:
        raise ValueError("No profit/target column found.")
    profit_col = profit_candidates[0]

    # Detect date column
    date_cols = [c for c in df.columns if "date" in c or "day" in c or "month" in c]
    if date_cols:
        date_col = date_cols[0]
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.sort_values(date_col).reset_index(drop=True)
        except Exception:
            df["__time"] = pd.RangeIndex(len(df))
            date_col = "__time"
    else:
        df["__time"] = pd.date_range(start="2020-01-01", periods=len(df), freq="D")
        date_col = "__time"

    df = df.rename(columns={profit_col: "profit", date_col: "date"})
    df = df[["date"] + [c for c in df.columns if c not in ["date"]]]
    return df


def create_time_features(df, date_col="date"):
    d = df.copy()
    d["day"] = d[date_col].dt.day
    d["month"] = d[date_col].dt.month
    d["weekday"] = d[date_col].dt.weekday
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["weekday_sin"] = np.sin(2 * np.pi * d["weekday"] / 7)
    d["weekday_cos"] = np.cos(2 * np.pi * d["weekday"] / 7)
    return d


def build_lag_features(df, lags=(1,2,3,7,14,30)):
    df2 = df.copy()
    if len(df) <= 2:
        return df2

    safe_lags = [lag for lag in lags if lag < len(df)]
    for lag in safe_lags:
        df2[f"lag_{lag}"] = df2["profit"].shift(lag)

    if len(df) > 7:
        df2["rolling_7_mean"] = df2["profit"].rolling(window=7, min_periods=1).mean().shift(1)
    if len(df) > 30:
        df2["rolling_30_mean"] = df2["profit"].rolling(window=30, min_periods=1).mean().shift(1)

    df2 = df2.fillna(method="bfill").fillna(method="ffill").reset_index(drop=True)
    return df2


def select_engineered_feature_columns(df_features):
    engineered = []
    for c in df_features.columns:
        if c in ("date", "profit"):
            continue
        if np.issubdtype(df_features[c].dtype, np.number):  # ensure numeric only
            engineered.append(c)
    return engineered


def train_model(df_features, target="profit"):
    # log-transform for stability
    df_features[target] = np.log1p(df_features[target].clip(lower=0))# remove this and do research 

    feature_cols = select_engineered_feature_columns(df_features)
    if len(feature_cols) == 0:
        raise ValueError("No numeric features available for training")

    X = df_features[feature_cols].astype(float)  # force numeric
    y = df_features[target].astype(float)

    if len(X) < 10:
        model = XGBRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        metrics = {"mae": None, "rmse": None, "r2": None, "note": "Dataset too small, trained without CV"}
        return model, metrics, feature_cols

    # hyperparameter tuning
    param_grid = {
        "xgb__n_estimators": [200, 500],
        "xgb__max_depth": [3, 6, 8],
        "xgb__learning_rate": [0.05, 0.1],
        "xgb__subsample": [0.8, 1.0]
    }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("xgb", XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
    ])

    tscv = TimeSeriesSplit(n_splits=3)
    grid = GridSearchCV(pipe, param_grid, scoring="r2", cv=tscv, n_jobs=-1, verbose=0)
    grid.fit(X, y)
    best_model = grid.best_estimator_

    preds = best_model.predict(X)
    metrics = {
        "mae": float(mean_absolute_error(y, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y, preds))),
        "r2": float(r2_score(y, preds))
    }

    return best_model, metrics, feature_cols


def forecast_future(df_orig, model, feature_cols, horizon=15):
    df = df_orig.copy().reset_index(drop=True)
    preds = []
    for step in range(horizon):
        next_date = df["date"].max() + timedelta(days=1)
        row = {"date": next_date, "day": next_date.day, "month": next_date.month, "weekday": next_date.weekday()}
        row["month_sin"] = np.sin(2 * np.pi * row["month"] / 12)
        row["month_cos"] = np.cos(2 * np.pi * row["month"] / 12)
        row["weekday_sin"] = np.sin(2 * np.pi * row["weekday"] / 7)
        row["weekday_cos"] = np.cos(2 * np.pi * row["weekday"] / 7)

        for lag in [1,2,3,7,14,30]:
            if lag <= len(df):
                row[f"lag_{lag}"] = df["profit"].iloc[-lag]
        if len(df) > 7:
            row["rolling_7_mean"] = df["profit"].rolling(window=7, min_periods=1).mean().iloc[-1]
        if len(df) > 30:
            row["rolling_30_mean"] = df["profit"].rolling(window=30, min_periods=1).mean().iloc[-1]

        X_row = pd.DataFrame([[row.get(c, 0.0) for c in feature_cols]], columns=feature_cols)
        X_row = X_row.astype(float)
        yhat = model.predict(X_row)[0]
        yhat = np.expm1(yhat)  # reverse log transform

        preds.append({"date": row["date"], "predicted_profit": float(yhat)})
        df = pd.concat([df, pd.DataFrame([{"date": row["date"], "profit": yhat}])], ignore_index=True)

    return pd.DataFrame(preds)


# ------------- Gradio App ------------- #

def predict(file, horizon=15):
    try:
        df = read_dataset(file)

        if df.shape[1] == 2 and PROPHET_AVAILABLE: 
            prophet_df = df.rename(columns={"date": "ds", "profit": "y"})
            model = Prophet()
            model.fit(prophet_df)

            future = model.make_future_dataframe(periods=horizon)
            forecast = model.predict(future)
            preds = forecast[["ds", "yhat"]].tail(horizon).rename(columns={"ds": "date", "yhat": "predicted_profit"})

            fig = model.plot(forecast)

            metrics_text = "R² not applicable for Prophet"
            return preds, fig, metrics_text

  
        df = create_time_features(df)
        df_feat = build_lag_features(df)
        model, metrics, feature_cols = train_model(df_feat)

        preds = forecast_future(df_feat, model, feature_cols, horizon=horizon)

        joblib.dump({"model": model, "feature_cols": feature_cols}, "model_and_features.joblib")

        fig, ax = plt.subplots(figsize=(8,4))
        df.plot(x="date", y="profit", ax=ax, label="History")
        preds.plot(x="date", y="predicted_profit", ax=ax, label="Forecast", color="red")
        ax.set_title(f"Future Profit Forecast ({horizon} days)")
        ax.set_ylabel("Profit")

        # Format metrics for UI
        metrics_text = (
            f"R² Score: {metrics['r2']:.4f}\n"
            f"MAE: {metrics['mae']:.4f}\n"
            f"RMSE: {metrics['rmse']:.4f}"
        )

        return preds, fig, metrics_text

    except Exception as e:
        return pd.DataFrame([{"error": str(e)}]), None, f"Error: {str(e)}"


def launch_ui():
    demo = gr.Interface(
        fn=predict,
        inputs=[
            gr.File(file_types=[".xlsx", ".csv", ".zip"], label="Upload dataset (CSV/XLSX or ZIP)"),
            gr.Slider(1, 30, value=15, step=1, label="Number of future days to predict")
        ],
        outputs=[
            gr.Dataframe(label="Predicted Future Profits"),
            gr.Plot(label="Forecast Plot"),
            gr.Textbox(label="Model Performance (R², MAE, RMSE)")  # <-- now visible
        ],
        title="Future Profit Predictor",
        description="Upload dataset or ZIP file to predict future profits. If only date & profit are present, Prophet is used."
    )
    demo.launch(share=True)




# ------------- CLI ------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default=None, help="Path to CSV/XLSX or ZIP file")
    p.add_argument("--predict-horizon", type=int, default=15, help="Number of future days to predict")
    p.add_argument("--no-ui", action="store_true", help="Run only CLI without launching web UI")
    return p.parse_args()


def main():
    args = parse_args()

    if args.input:
        df = read_dataset(args.input)

        if df.shape[1] == 2 and PROPHET_AVAILABLE:
            prophet_df = df.rename(columns={"date": "ds", "profit": "y"})
            model = Prophet()
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=args.predict_horizon)
            forecast = model.predict(future)
            preds = forecast[["ds", "yhat"]].tail(args.predict_horizon).rename(columns={"ds": "date", "yhat": "predicted_profit"})
            preds.to_csv("predictions.csv", index=False)
            print("Forecast generated using Prophet.")
        else:
            df = create_time_features(df)
            df_feat = build_lag_features(df)
            model, metrics, feature_cols = train_model(df_feat)

            preds = forecast_future(df_feat, model, feature_cols, horizon=args.predict_horizon)

            preds.to_csv("predictions.csv", index=False)
            pd.DataFrame([metrics]).to_csv("training_metrics.csv", index=False)
            joblib.dump({"model": model, "feature_cols": feature_cols}, "model_and_features.joblib")

            print(f"Training metrics: {metrics}")
            print(f"R² Score: {metrics['r2']:.4f}")
            print(f"Predictions saved to predictions.csv")
            print(f"Model and features saved to model_and_features.joblib")

    if not args.no_ui:
        launch_ui()


if __name__ == "__main__":
    main()
