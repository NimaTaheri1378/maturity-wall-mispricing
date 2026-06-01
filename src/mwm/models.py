from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mwm.io import write_json, write_parquet
from mwm.paths import ensure_project_dirs, project_root


BASE_FEATURES = [
    "refi_pressure", "maturity_wall_24m", "maturity_hhi", "floating_rate_share",
    "secured_share", "cash_to_assets", "book_leverage", "interest_coverage",
    "profitability", "investment", "size", "book_to_market_proxy", "momentum_12_2",
    "illiquidity_proxy", "analyst_coverage", "forecast_dispersion", "credit_spread",
    "term_spread", "loan_amount", "loan_due_24m", "revolver_share", "covenant_proxy",
    "issuance_access",
]
BUCKETS = ["debt_due_6m", "debt_due_12m", "debt_due_24m", "debt_due_36m", "debt_due_60m", "debt_due_84m", "debt_due_120m"]


def _load(root: Path) -> pd.DataFrame:
    df = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["date"] <= "2016-12-31"]
    val = df[(df["date"] > "2016-12-31") & (df["date"] <= "2020-12-31")]
    test = df[(df["date"] > "2020-12-31") & (df["date"] <= "2025-12-31")]
    return train, val, test


def _feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = [c for c in BASE_FEATURES + BUCKETS if c in df.columns]
    return _coerce_features(df, cols), cols


def _coerce_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].replace([np.inf, -np.inf], np.nan)
    for col in cols:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    return x.astype("float32")


def _elastic_net(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, dict]:
    x_train, cols = _feature_matrix(train)
    x_test = _coerce_features(test, cols)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, max_iter=5000, n_jobs=4),
    )
    y_train = pd.to_numeric(train["next_excess_ret"], errors="coerce").astype("float32")
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    y_test = pd.to_numeric(test["next_excess_ret"], errors="coerce").astype("float32")
    return pred, {"n_features": len(cols), "rmse": float(np.sqrt(mean_squared_error(y_test, pred)))}


def _lightgbm(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, mode: str) -> tuple[np.ndarray, dict, object]:
    import lightgbm as lgb

    x_train, cols = _feature_matrix(train)
    x_val = _coerce_features(val, cols)
    x_test = _coerce_features(test, cols)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 612,
    }
    try:
        params["device"] = "gpu"
        model = lgb.train(
            params,
            lgb.Dataset(x_train, label=pd.to_numeric(train["next_excess_ret"], errors="coerce").astype("float32").to_numpy()),
            valid_sets=[lgb.Dataset(x_val, label=pd.to_numeric(val["next_excess_ret"], errors="coerce").astype("float32").to_numpy())],
            num_boost_round=100 if mode == "smoke" else 1500,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
        )
        gpu_used = True
    except Exception:
        params.pop("device", None)
        model = lgb.train(
            params,
            lgb.Dataset(x_train, label=pd.to_numeric(train["next_excess_ret"], errors="coerce").astype("float32").to_numpy()),
            valid_sets=[lgb.Dataset(x_val, label=pd.to_numeric(val["next_excess_ret"], errors="coerce").astype("float32").to_numpy())],
            num_boost_round=100 if mode == "smoke" else 1500,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
        )
        gpu_used = False
    pred = model.predict(x_test, num_iteration=model.best_iteration)
    meta = {
        "n_features": len(cols),
        "rmse": float(np.sqrt(mean_squared_error(pd.to_numeric(test["next_excess_ret"], errors="coerce").astype("float32"), pred))),
        "gpu_used": gpu_used,
        "best_iteration": int(model.best_iteration or 0),
        "features": cols,
    }
    return pred, meta, model


def _sequence_model(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, mode: str) -> tuple[np.ndarray, dict]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    cols = [c for c in BUCKETS if c in train.columns]
    if len(cols) < 3:
        return np.full(len(test), np.nan), {"skipped": "not_enough_debt_bucket_columns"}
    med = train[cols].replace([np.inf, -np.inf], np.nan).median()
    def tensor(df: pd.DataFrame) -> torch.Tensor:
        xdf = df[cols].replace([np.inf, -np.inf], np.nan)
        for col in cols:
            xdf[col] = pd.to_numeric(xdf[col], errors="coerce")
        x = np.log1p(xdf.fillna(med).clip(lower=0).to_numpy(dtype="float32"))
        scale = np.nanstd(x, axis=0)
        scale[scale == 0] = 1
        return torch.tensor(x / scale, dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(pd.to_numeric(train["next_excess_ret"], errors="coerce").to_numpy(dtype="float32")).view(-1, 1)
    y_val = torch.tensor(pd.to_numeric(val["next_excess_ret"], errors="coerce").to_numpy(dtype="float32")).view(-1, 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv1d(16, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    ).to(device)
    loader = DataLoader(TensorDataset(tensor(train), y_train), batch_size=4096, shuffle=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    epochs = 2 if mode == "smoke" else 25
    best_val = np.inf
    best_state = None
    for _ in range(epochs):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(tensor(val).to(device)), y_val.to(device)).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(tensor(test).to(device)).detach().cpu().numpy().ravel()
    return pred, {"rmse": float(np.sqrt(mean_squared_error(pd.to_numeric(test["next_excess_ret"], errors="coerce").astype("float32"), pred))), "device": str(device), "epochs": epochs}


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    df = _load(root).replace([np.inf, -np.inf], np.nan).dropna(subset=["next_excess_ret"]).copy()
    train, val, test = _split(df)
    if mode == "smoke":
        train = train.sample(min(len(train), 20000), random_state=612)
        val = val.sample(min(len(val), 8000), random_state=612)
        test = test.sample(min(len(test), 8000), random_state=612)
    preds = test[["permno", "date", "next_excess_ret", "refi_pressure"]].copy()
    en_pred, en_meta = _elastic_net(train, test)
    lgb_pred, lgb_meta, lgb_model = _lightgbm(train, val, test, mode)
    seq_pred, seq_meta = _sequence_model(train, val, test, mode)
    preds["pred_elastic_net"] = en_pred
    preds["pred_lightgbm"] = lgb_pred
    preds["pred_sequence"] = seq_pred
    write_parquet(dirs["processed"] / "model_predictions.parquet", preds)
    try:
        import shap

        x_all, cols = _feature_matrix(test)
        x_sample = x_all.sample(min(len(x_all), 3000), random_state=612)
        explainer = shap.TreeExplainer(lgb_model)
        values = explainer.shap_values(x_sample)
        shap_df = pd.DataFrame(values, columns=cols)
        shap_df["row_id"] = range(len(shap_df))
        write_parquet(dirs["processed"] / "lightgbm_shap_values.parquet", shap_df)
        write_parquet(dirs["processed"] / "lightgbm_shap_features.parquet", x_sample.reset_index(drop=True))
        shap_status = "ok"
    except Exception as exc:  # noqa: BLE001
        shap_status = f"failed:{type(exc).__name__}:{str(exc)[:200]}"
    write_json(
        dirs["manifests"] / f"models_{mode}.json",
        {
            "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "mode": mode,
            "train_rows": int(len(train)),
            "validation_rows": int(len(val)),
            "test_rows": int(len(test)),
            "elastic_net": en_meta,
            "lightgbm": lgb_meta,
            "sequence_model": seq_meta,
            "shap_status": shap_status,
        },
    )
    print(f"models_ok train={len(train)} val={len(val)} test={len(test)} lgb_gpu={lgb_meta['gpu_used']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), args.mode)


if __name__ == "__main__":
    main()
