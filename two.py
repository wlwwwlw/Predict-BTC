from __future__ import annotations

import os
import json
import warnings
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from prophet import Prophet

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import mlflow
import mlflow.statsmodels
import mlflow.tensorflow

warnings.filterwarnings("ignore")

# =========================
# Config (под твой датасет)
# =========================
TIME_COL = "Datetime"
TARGET_COL_DEFAULT = "BTC_USDT_1h_close"

TRAIN_FRAC = 0.50
TEST_FRAC = 0.05
N_TESTS = 10

# порог переобучения: если лучший RMSE на окне > baseline_rmse * RETRAIN_MULT -> retrain
RETRAIN_MULT = 1.30

# частота временного ряда (почасовой)
PROPHET_FREQ = "H"

# сезонность SARIMA (сутки = 24 часа)
SARIMA_SEASON_LENGTH = 24

ART_DIR = "artifacts"
LOG_DIR = os.path.join(ART_DIR, "logs")
PLOT_DIR = os.path.join(ART_DIR, "plots")
MODEL_DIR = os.path.join(ART_DIR, "models")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

LOG_PATH = os.path.join(LOG_DIR, "training_log.txt")


# =========================
# Logging helpers
# =========================
def log_print(msg: str):
    print(msg)
    _LOG_FILE.write(msg + "\n")
    _LOG_FILE.flush()


def safe_log_param(key: str, value: Any):
    """
    MLflow запрещает менять значение param с тем же ключом в рамках одного run.
    Поэтому мы логируем "без падения": если ключ уже есть — просто игнорируем.
    """
    try:
        mlflow.log_param(key, value)
    except Exception:
        pass


def safe_log_params(d: Dict[str, Any]):
    for k, v in d.items():
        safe_log_param(k, v)


# =========================
# Math helpers
# =========================
def _safe_log1p(y):
    return np.log1p(np.asarray(y, dtype=float))


def _safe_expm1(y):
    return np.expm1(np.asarray(y, dtype=float))


def _clip_nonnegative(x):
    return np.maximum(np.asarray(x, dtype=float), 0.0)


def smape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + eps)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def eval_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred))
    s = smape(y_true, y_pred)
    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = float("nan")
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "SMAPE": s, "R2": r2}


# =========================
# Split logic: 50% + 10×5% (по времени)
# =========================
def make_splits(y: np.ndarray, dates: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    n = len(y)
    train_size = int(TRAIN_FRAC * n)
    test_size = int(TEST_FRAC * n)

    # если данных мало — подрежем test_size так, чтобы уместились все 10 окон
    max_total_test = n - train_size
    if max_total_test <= 0:
        raise ValueError("Слишком мало данных: train забирает всё.")
    if test_size * N_TESTS > max_total_test:
        test_size = max(1, max_total_test // N_TESTS)

    y_train = y[:train_size]
    dates_train = dates[:train_size]

    tests, tests_dates = [], []
    for i in range(N_TESTS):
        a = train_size + i * test_size
        b = a + test_size
        if a >= n:
            break
        b = min(b, n)
        tests.append(y[a:b])
        tests_dates.append(dates[a:b])

    if len(tests) < N_TESTS:
        log_print(f"[WARN] Получилось тестовых окон: {len(tests)} вместо {N_TESTS} (данных меньше, чем ожидали).")

    return y_train, dates_train, tests, tests_dates


def plot_split(dates_train, y_train, test_dates, test_arrays, path):
    plt.figure(figsize=(14, 5))
    plt.plot(dates_train, y_train, label="Train", linewidth=2)
    for i, arr in enumerate(test_arrays):
        plt.plot(test_dates[i], arr, label=f"Test_{i+1}", linewidth=1)
    plt.title("Разбиение: 50% train + 10×5% test")
    plt.xlabel("Datetime")
    plt.ylabel("Target")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_predictions(dates, y_true, preds_by_model: Dict[str, np.ndarray], path: str, title: str):
    plt.figure(figsize=(14, 6))
    plt.plot(dates, y_true, label="True", linewidth=2)
    for name, pred in preds_by_model.items():
        plt.plot(dates, pred, linestyle="--", label=name, linewidth=1.6, alpha=0.85)
    plt.title(title)
    plt.xlabel("Datetime")
    plt.ylabel("Target")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# =========================
# Models (как в примере)
# =========================
class ARIMAModel:
    def __init__(self, order=(2, 1, 2), trend="n", use_log=True):
        self.model = None
        self.order_ = tuple(order)
        self.trend = trend
        self.use_log = use_log

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        y_fit = _safe_log1p(y) if self.use_log else y
        self.model = ARIMA(
            y_fit,
            order=self.order_,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(method_kwargs={"maxiter": 500})

    def predict(self, steps):
        fc = self.model.get_forecast(steps=int(steps)).predicted_mean
        pred = np.asarray(fc, dtype=float)
        pred = _safe_expm1(pred) if self.use_log else pred
        return _clip_nonnegative(pred)


class SARIMAModel:
    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 0, 1, SARIMA_SEASON_LENGTH), trend="n", use_log=True):
        self.model = None
        self.order_ = tuple(order)
        self.seasonal_order_ = tuple(seasonal_order)
        self.trend = trend
        self.use_log = use_log

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        y_fit = _safe_log1p(y) if self.use_log else y
        self.model = SARIMAX(
            y_fit,
            order=self.order_,
            seasonal_order=self.seasonal_order_,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, method_kwargs={"maxiter": 500})

    def predict(self, steps):
        fc = self.model.get_forecast(steps=int(steps)).predicted_mean
        pred = np.asarray(fc, dtype=float)
        pred = _safe_expm1(pred) if self.use_log else pred
        return _clip_nonnegative(pred)


class ProphetModel:
    def __init__(self, yearly=True, weekly=True, daily=True, interval_width=0.95, changepoint_prior_scale=0.05):
        self.model = None
        self.yearly = yearly
        self.weekly = weekly
        self.daily = daily
        self.interval_width = interval_width
        self.changepoint_prior_scale = changepoint_prior_scale

    def fit(self, y, dates):
        y = np.asarray(y, dtype=float)
        dates = pd.to_datetime(np.asarray(dates))
        dfp = pd.DataFrame({"ds": dates, "y": y})
        self.model = Prophet(
            yearly_seasonality=self.yearly,
            weekly_seasonality=self.weekly,
            daily_seasonality=self.daily,
            interval_width=self.interval_width,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )
        # приглушаем лишний вывод prophet
        import sys
        with open(os.devnull, "w") as devnull:
            old = sys.stdout
            sys.stdout = devnull
            self.model.fit(dfp)
            sys.stdout = old

    def predict(self, steps, freq="H"):
        future = self.model.make_future_dataframe(periods=int(steps), freq=freq)
        forecast = self.model.predict(future)
        pred = forecast["yhat"].values[-int(steps):]
        return _clip_nonnegative(pred)


class LSTMModel:
    def __init__(self, lookback=24, epochs=30, batch_size=64, dropout=0.2, patience=8):
        self.model = None
        self.scaler = MinMaxScaler()
        self.lookback = int(lookback)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.dropout = float(dropout)
        self.patience = int(patience)

    def _make_xy(self, y_scaled):
        X, Y = [], []
        for i in range(len(y_scaled) - self.lookback):
            X.append(y_scaled[i:i + self.lookback])
            Y.append(y_scaled[i + self.lookback])
        X = np.array(X).reshape(-1, self.lookback, 1)
        Y = np.array(Y).reshape(-1, 1)
        return X, Y

    def fit(self, y):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        y_scaled = self.scaler.fit_transform(y)

        X, Y = self._make_xy(y_scaled)
        if len(X) < 50:
            raise ValueError("Слишком мало данных для LSTM при данном lookback.")

        self.model = Sequential([
            LSTM(64, input_shape=(self.lookback, 1), return_sequences=True),
            Dropout(self.dropout),
            LSTM(32),
            Dropout(self.dropout),
            Dense(16, activation="relu"),
            Dense(1),
        ])
        self.model.compile(optimizer="adam", loss="mse")

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, self.patience // 3), min_lr=1e-6),
        ]

        self.model.fit(
            X, Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )

    def predict(self, y_last, steps):
        y_last = np.asarray(y_last, dtype=float).reshape(-1, 1)
        y_scaled = self.scaler.transform(y_last)

        if len(y_scaled) < self.lookback:
            raise ValueError(f"Нужно минимум {self.lookback} последних точек для predict().")

        preds = []
        current = y_scaled[-self.lookback:].copy()

        for _ in range(int(steps)):
            pred = self.model.predict(current.reshape(1, self.lookback, 1), verbose=0)
            preds.append(pred[0, 0])
            current = np.vstack([current[1:], pred])

        preds = np.array(preds).reshape(-1, 1)
        preds_inv = self.scaler.inverse_transform(preds).flatten()
        return _clip_nonnegative(preds_inv)


def fit_model(name: str, model_obj, y, dates):
    if name == "Prophet":
        model_obj.fit(y, dates)
    else:
        model_obj.fit(y)


def predict_model(name: str, model_obj, y_hist, steps):
    if name == "LSTM":
        lb = model_obj.lookback
        return model_obj.predict(y_hist[-lb:], steps)
    if name == "Prophet":
        return model_obj.predict(steps, freq=PROPHET_FREQ)
    return model_obj.predict(steps)


# =========================
# CLI
# =========================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="merged_fix_to_hour.csv", help="Path to merged_fix_to_hour.csv")
    p.add_argument("--experiment", default="bitcoin_pulse_ts", help="MLflow experiment name")
    p.add_argument("--run-name", default=None, help="MLflow run name")
    return p.parse_args()


# =========================
# MAIN (как в 111.txt: всё внутри mlflow.start_run)
# =========================
if __name__ == "__main__":
    args = parse_args()

    # чтобы не было "залипшего" run
    try:
        mlflow.end_run()
    except Exception:
        pass

    _LOG_FILE = open(LOG_PATH, "w", encoding="utf-8")
    start_time = datetime.now()

    mlflow.set_experiment(args.experiment)
    run_name = args.run_name or f"ts_run_{start_time.strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):
        # ---------- Step 1 ----------
        log_print("1.")
        log_print("-" * 80)

        df = pd.read_csv(args.data)
        if TIME_COL not in df.columns:
            raise ValueError(f"Нет колонки времени {TIME_COL}. Колонки: {list(df.columns)[:30]}")

        df[TIME_COL] = pd.to_datetime(df[TIME_COL])
        df = df.sort_values(TIME_COL).reset_index(drop=True)

        target_col = TARGET_COL_DEFAULT
        if target_col not in df.columns:
            candidates = [c for c in df.columns if ("close" in c.lower() and "btc" in c.lower())]
            if candidates:
                target_col = candidates[0]
                log_print(f"[INFO] Target auto-selected: {target_col}")
            else:
                raise ValueError(f"Нет колонки цели {TARGET_COL_DEFAULT}. Колонки: {list(df.columns)[:30]}")

        y_full = df[target_col].values.astype(float)
        dates_full = df[TIME_COL].values

        y_train, dates_train, test_arrays, test_dates = make_splits(y_full, dates_full)

        total_samples = len(y_full)
        train_size = len(y_train)
        test_size = len(test_arrays[0]) if len(test_arrays) else 0

        log_print(f"Всего: {total_samples}")
        log_print(f"Размер train: {train_size} ({train_size / total_samples * 100:.1f}%)")
        log_print(f"Размер каждого test: {test_size} ({(test_size / total_samples * 100.0) if total_samples else 0:.1f}%)")
        log_print(f"Количество test: {len(test_arrays)}")

        safe_log_params({
            "dataset": os.path.basename(args.data),
            "time_col": TIME_COL,
            "target": target_col,
            "total_samples": int(total_samples),
            "train_size": int(train_size),
            "test_size": int(test_size),
            "n_tests": int(len(test_arrays)),
            "train_frac": float(TRAIN_FRAC),
            "test_frac_each": float(TEST_FRAC),
        })

        split_plot_path = os.path.join(PLOT_DIR, "01_data_split.png")
        plot_split(dates_train, y_train, test_dates, test_arrays, split_plot_path)
        mlflow.log_artifact(split_plot_path)
        log_print(f"График разбиения данных: {split_plot_path}\n")

        # ---------- Step 2 ----------
        log_print("2.")
        log_print("-" * 80)
        log_print("Модели грузим")

        arima_model = ARIMAModel(order=(2, 1, 2), use_log=True)
        sarima_model = SARIMAModel(order=(1, 1, 1), seasonal_order=(1, 0, 1, SARIMA_SEASON_LENGTH), use_log=True)
        prophet_model = ProphetModel(yearly=True, weekly=True, daily=True, changepoint_prior_scale=0.05)
        lstm_model = LSTMModel(lookback=24, epochs=30, batch_size=64, dropout=0.2, patience=8)

        models = {
            "ARIMA": arima_model,
            "SARIMA": sarima_model,
            "Prophet": prophet_model,
            "LSTM": lstm_model,
        }

        # ВАЖНО: логируем params безопасно (не упадёт, даже если ключ уже был)
        safe_log_params({
            "arima_order": str(arima_model.order_),
            "sarima_order": str(sarima_model.order_),
            "sarima_seasonal_order": str(sarima_model.seasonal_order_),
            "sarima_season_length": int(SARIMA_SEASON_LENGTH),
            "lstm_lookback": int(lstm_model.lookback),
            "lstm_epochs": int(lstm_model.epochs),
            "lstm_batch_size": int(lstm_model.batch_size),
            "lstm_dropout": float(lstm_model.dropout),
            "lstm_patience": int(lstm_model.patience),
            "prophet_changepoint_prior_scale": float(prophet_model.changepoint_prior_scale),
            "prophet_interval_width": float(prophet_model.interval_width),
            "prophet_freq": PROPHET_FREQ,
        })

        log_print("Обучение ARIMA")
        fit_model("ARIMA", arima_model, y_train, dates_train)
        log_print("ARIMA обучена")

        log_print("Обучение SARIMA")
        fit_model("SARIMA", sarima_model, y_train, dates_train)
        log_print("SARIMA обучена")

        log_print("Обучение Prophet")
        fit_model("Prophet", prophet_model, y_train, dates_train)
        log_print("Prophet обучена")

        log_print("Обучение LSTM")
        fit_model("LSTM", lstm_model, y_train, dates_train)
        log_print("LSTM обучена\n")

        # ---------- Step 3: baseline ----------
        log_print("3.")
        log_print("-" * 80)

        if not test_arrays:
            raise ValueError("Нет тестовых окон — проверь размер датасета/параметры разбиения.")

        test_1 = test_arrays[0]
        best_model = None
        best_rmse = float("inf")
        history_models: Dict[str, List[Dict[str, float]]] = {name: [] for name in models.keys()}
        baseline_metrics: Dict[str, Dict[str, float]] = {}

        for name, model in models.items():
            try:
                pred = predict_model(name, model, y_train, len(test_1))
                m = eval_metrics(test_1, pred)
                baseline_metrics[name] = m
                history_models[name].append(m)
                log_print(f"{name}: RMSE={m['RMSE']:.4f} | MAE={m['MAE']:.4f} | "
                          f"MAPE={m['MAPE']:.6f} | SMAPE={m['SMAPE']:.6f} | R2={m['R2']:.4f}")

                if m["RMSE"] < best_rmse:
                    best_rmse = m["RMSE"]
                    best_model = name
            except Exception as e:
                log_print(f"✗ {name} ошибка: {e}")

        log_print(f"\nБазовая модель: {best_model} (RMSE={best_rmse:.4f})\n")

        for model_name, m in baseline_metrics.items():
            mlflow.log_metrics({
                f"{model_name}_RMSE": m["RMSE"],
                f"{model_name}_MAE": m["MAE"],
                f"{model_name}_MAPE": m["MAPE"],
                f"{model_name}_SMAPE": m["SMAPE"],
                f"{model_name}_R2": m["R2"],
            }, step=1)

        safe_log_param("baseline_model", best_model)
        mlflow.log_metric("baseline_best_rmse", float(best_rmse))

        # ---------- Step 4: online selection + retrain ----------
        log_print("4.")
        log_print("-" * 80)

        base_model = best_model
        base_rmse = best_rmse
        rmse_threshold = best_rmse * RETRAIN_MULT

        safe_log_params({
            "rmse_threshold_multiplier": float(RETRAIN_MULT),
            "rmse_threshold": float(rmse_threshold),
        })

        algorithm_log = []
        retraining_events = []

        y_train_expanded = y_train.copy()
        dates_train_expanded = dates_train.copy()

        best_model_metrics_by_iter = []
        best_model_preds_concat = []
        best_model_true_concat = []

        for test_idx in range(len(test_arrays)):
            log_print("=" * 80)
            log_print(f"ИТЕРАЦИЯ {test_idx + 1}: TEST_{test_idx + 1}")
            log_print("=" * 80)

            test_data = test_arrays[test_idx]
            test_date = test_dates[test_idx]

            current_metrics: Dict[str, Dict[str, float]] = {}
            current_preds: Dict[str, np.ndarray] = {}

            for name, model in models.items():
                try:
                    pred = predict_model(name, model, y_train_expanded, len(test_data))
                    current_preds[name] = pred
                    m = eval_metrics(test_data, pred)
                    current_metrics[name] = m
                    history_models[name].append(m)

                    mark = "BASE" if name == base_model else "   "
                    log_print(f"{mark} {name}: RMSE={m['RMSE']:.4f} | MAE={m['MAE']:.4f} | "
                              f"MAPE={m['MAPE']:.6f} | SMAPE={m['SMAPE']:.6f} | R2={m['R2']:.4f}")
                except Exception as e:
                    log_print(f"{name} ошибка: {e}")

            # выбираем лучшую на окне
            best_model_current = base_model
            best_rmse_current = float("inf")
            for name, m in current_metrics.items():
                if m["RMSE"] < best_rmse_current:
                    best_rmse_current = m["RMSE"]
                    best_model_current = name

            step = int(test_idx + 1)

            # логируем метрики всех моделей
            for model_name, m in current_metrics.items():
                mlflow.log_metrics({
                    f"{model_name}_RMSE": m["RMSE"],
                    f"{model_name}_MAE": m["MAE"],
                    f"{model_name}_MAPE": m["MAPE"],
                    f"{model_name}_SMAPE": m["SMAPE"],
                    f"{model_name}_R2": m["R2"],
                }, step=step)

            best_m = current_metrics.get(best_model_current)
            if best_m is not None:
                mlflow.log_metrics({
                    "BEST_window_RMSE": best_m["RMSE"],
                    "BEST_window_MAE": best_m["MAE"],
                    "BEST_window_MAPE": best_m["MAPE"],
                    "BEST_window_SMAPE": best_m["SMAPE"],
                    "BEST_window_R2": best_m["R2"],
                }, step=step)
                mlflow.set_tag(f"iter_{step}_best_model", best_model_current)

                best_model_metrics_by_iter.append({"iteration": step, "best_model": best_model_current, **best_m})
                best_model_preds_concat.append(current_preds[best_model_current])
                best_model_true_concat.append(test_data)

            # смена базовой
            if best_model_current != base_model:
                log_print(f"\n  ПЕРЕКЛЮЧЕНИЕ: {base_model} -> {best_model_current}")
                algorithm_log.append({
                    "iteration": step,
                    "action": "model_switch",
                    "from": base_model,
                    "to": best_model_current,
                    "new_rmse": float(best_rmse_current),
                })
                base_model = best_model_current
                base_rmse = best_rmse_current
                mlflow.log_metric("model_switch", 1.0, step=step)
            else:
                mlflow.log_metric("model_switch", 0.0, step=step)

            mlflow.log_metric("iter_best_rmse", float(best_rmse_current), step=step)
            mlflow.log_metric("train_size_expanded", float(len(y_train_expanded)), step=step)

            # retrain?
            if best_rmse_current > rmse_threshold:
                log_print("\n  ПАДЕНИЕ ТОЧНОСТИ ОБНАРУЖЕНО -> ПЕРЕОБУЧЕНИЕ")
                mlflow.log_metric("retrain_event", 1.0, step=step)

                # расширяем train
                y_train_expanded = np.concatenate([y_train_expanded, test_data])
                dates_train_expanded = np.concatenate([dates_train_expanded, test_date])

                for name, model in models.items():
                    try:
                        fit_model(name, model, y_train_expanded, dates_train_expanded)
                    except Exception as e:
                        log_print(f"     {name} ошибка переобучения: {e}")

                retraining_events.append({
                    "iteration": step,
                    "trigger_rmse": float(best_rmse_current),
                    "threshold": float(rmse_threshold),
                    "train_size": int(len(y_train_expanded)),
                })
            else:
                mlflow.log_metric("retrain_event", 0.0, step=step)
                y_train_expanded = np.concatenate([y_train_expanded, test_data])
                dates_train_expanded = np.concatenate([dates_train_expanded, test_date])

            # график прогнозов на окне
            p = os.path.join(PLOT_DIR, f"test_{step:02d}_predictions.png")
            plot_predictions(test_date, test_data, current_preds, p, f"Прогнозы моделей на TEST_{step}")
            mlflow.log_artifact(p)

        # агрегированные метрики по "лучшей модели" на всех тестах
        if best_model_preds_concat and best_model_true_concat:
            y_pred_all = np.concatenate(best_model_preds_concat)
            y_true_all = np.concatenate(best_model_true_concat)
            m_all = eval_metrics(y_true_all, y_pred_all)
            mlflow.log_metrics({
                "BEST_overall_RMSE": m_all["RMSE"],
                "BEST_overall_MAE": m_all["MAE"],
                "BEST_overall_MAPE": m_all["MAPE"],
                "BEST_overall_SMAPE": m_all["SMAPE"],
                "BEST_overall_R2": m_all["R2"],
            })

        # ---------- Step 5 ----------
        log_print("5.")
        log_print("=" * 80)

        safe_log_param("final_model", base_model)
        mlflow.log_metric("final_rmse", float(base_rmse))

        # JSON artifacts
        algo_path = os.path.join(ART_DIR, "algorithm_log.json")
        with open(algo_path, "w", encoding="utf-8") as f:
            json.dump(algorithm_log, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(algo_path)

        retrain_path = os.path.join(ART_DIR, "retraining_events.json")
        with open(retrain_path, "w", encoding="utf-8") as f:
            json.dump(retraining_events, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(retrain_path)

        bestwin_path = os.path.join(ART_DIR, "best_model_metrics_by_iter.json")
        with open(bestwin_path, "w", encoding="utf-8") as f:
            json.dump(best_model_metrics_by_iter, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(bestwin_path)

        # summary plot: RMSE/MAE/MAPE curves
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        ax = axes[0, 0]
        for model_name, hist in history_models.items():
            rmses = [h["RMSE"] for h in hist]
            ax.plot(range(1, len(rmses) + 1), rmses, "o-", label=model_name, linewidth=2, markersize=4)
        ax.set_title("RMSE по моделям на всех оценках")
        ax.set_xlabel("Оценка (итерация)")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        for model_name, hist in history_models.items():
            maes = [h["MAE"] for h in hist]
            ax.plot(range(1, len(maes) + 1), maes, "s-", label=model_name, linewidth=2, markersize=4)
        ax.set_title("MAE по моделям на всех оценках")
        ax.set_xlabel("Оценка (итерация)")
        ax.set_ylabel("MAE")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        for model_name, hist in history_models.items():
            mapes = [h["MAPE"] for h in hist]
            ax.plot(range(1, len(mapes) + 1), mapes, "^-", label=model_name, linewidth=2, markersize=4)
        ax.set_title("MAPE по моделям на всех оценках")
        ax.set_xlabel("Оценка (итерация)")
        ax.set_ylabel("MAPE")
        ax.legend()
        ax.grid(True, alpha=0.3)

        axes[1, 1].axis("off")
        axes[1, 1].text(
            0.05, 0.95,
            f"Final model: {base_model}\nFinal RMSE: {base_rmse:.4f}\nRetrains: {len(retraining_events)}",
            fontsize=12, family="monospace", transform=axes[1, 1].transAxes, va="top"
        )

        plt.tight_layout()
        metrics_plot_path = os.path.join(PLOT_DIR, "03_metrics_comparison.png")
        plt.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(metrics_plot_path)

        # save/log best model to MLflow (как у одногруппника)
        best_model_name = base_model
        model_obj = models[best_model_name]

        meta = {
            "best_model": best_model_name,
            "final_rmse": float(base_rmse),
            "rmse_threshold": float(rmse_threshold),
            "train_size_final": int(len(y_train_expanded)),
            "timestamp": datetime.now().isoformat(),
            "mlflow_run_id": mlflow.active_run().info.run_id,
        }

        try:
            if best_model_name in ["ARIMA", "SARIMA"]:
                mlflow.statsmodels.log_model(model_obj.model, artifact_path="model")
                meta["mlflow_logged_as"] = "mlflow.statsmodels"
                meta["artifact_path"] = "model"
            elif best_model_name == "LSTM":
                mlflow.tensorflow.log_model(model_obj.model, artifact_path="model")
                meta["mlflow_logged_as"] = "mlflow.tensorflow"
                meta["artifact_path"] = "model"

                import pickle
                scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.pkl")
                with open(scaler_path, "wb") as f:
                    pickle.dump(model_obj.scaler, f)
                mlflow.log_artifact(scaler_path)

            elif best_model_name == "Prophet":
                import pickle
                model_path = os.path.join(MODEL_DIR, "prophet_best.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(model_obj.model, f)
                mlflow.log_artifact(model_path)
                meta["mlflow_logged_as"] = "artifact_pickle"
                meta["saved_as"] = model_path
            else:
                raise ValueError(f"Неизвестный тип модели: {best_model_name}")

            meta_path = os.path.join(MODEL_DIR, "best_model_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            mlflow.log_artifact(meta_path)

        except Exception as e:
            log_print(f"Ошибка при сохранении модели: {e}")

        # финальные логи
        log_print(f"Завершение: {datetime.now()}")
        log_print(f"Время выполнения: {datetime.now() - start_time}")

        _LOG_FILE.close()
        mlflow.log_artifact(LOG_PATH)
