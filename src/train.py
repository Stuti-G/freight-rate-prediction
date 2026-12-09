import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from features import CAT, FEATURES, build, clean

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2]
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
              cat_smooth=20, max_cat_to_onehot=4, verbose=-1, n_jobs=1)
N_TREES = 800
OUTLIER_LOG_RESID = 0.4


def metrics(y, p):
    e = p - y
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE%": (np.abs(e) / y).mean() * 100, "MedAPE%": np.median(np.abs(e) / y) * 100}


def fit(X, y, seed=0, n=N_TREES, **kw):
    return lgb.LGBMRegressor(**{**PARAMS, **kw}, n_estimators=n, random_state=seed).fit(X, y)


def main():
    tr = clean(pd.read_csv(DATA / "train-test.csv"))
    va = clean(pd.read_csv(DATA / "validation.csv"))
    dec = pd.read_csv(DATA / "december-chart-inputs.csv", parse_dates=["date"])
    cats = {c: sorted(set(tr[c]) | set(va[c])) for c in CAT}
    X, y = build(tr, cats), np.log(tr["posted_rate"].values)
    month = tr["date"].dt.month.values

    oof = np.zeros(len(tr))
    for k in range(5):
        te = (month == 2 * k + 1) | (month == 2 * k + 2)
        oof[te] = fit(X[~te], y[~te], n=400).predict(X[te])
    bad = np.abs(y - oof) > OUTLIER_LOG_RESID
    print(f"label outliers: {bad.sum()} ({bad.mean():.2%}); "
          f"high={(y - oof > 0).__and__(bad).sum()} low={(y - oof < 0).__and__(bad).sum()}")

    # 2) time-ordered validation (mimics: train on the past, predict the next 2 months)
    folds = {"Jan-Jun -> Jul-Aug": (month <= 6, (month >= 7) & (month <= 8)),
             "Jan-Aug -> Sep-Oct": (month <= 8, month >= 9)}
    mi = np.log(tr["market_index"].fillna(tr.groupby("date")["market_index"].transform("median")))
    rows = []
    for fname, (a, b) in folds.items():
        e = b & ~bad                                   
        yt = np.exp(y[e])
        cases = {
            "A. Ridge on logs (baseline)": None,
            "B. LightGBM, raw labels": (X, a),
            "C. LightGBM, outliers removed (chosen)": (X, a & ~bad),
            "D. C + market_index": (X.assign(market_index=np.exp(mi)), a & ~bad),
            "E. C without day-of-week": (X.drop(columns="dow"), a & ~bad),
        }
        for name, spec in cases.items():
            if spec is None:
                Z = pd.DataFrame({"ld": X.log_dist, "w": X.weight.fillna(31000) / 1e4, "q": X.quote_signal,
                                  "q2": (X.quote_signal - 2) ** 2}).join(pd.get_dummies(X.equipment).astype(float))
                p = Ridge(1).fit(Z[a & ~bad], y[a & ~bad]).predict(Z[e])
            else:
                Xc, t = spec
                p = fit(Xc[t], y[t]).predict(Xc[e])
            rows.append({"fold": fname, "model": name, **metrics(yt, np.exp(p))})
    res = pd.DataFrame(rows)
    summary = res.groupby("model").mean(numeric_only=True).round(3)
    print(res.round(3).to_string(index=False)); print("\nMean over folds:\n", summary.to_string())
    res.to_csv(OUT / "cv_results.csv", index=False)
    json.dump({"outliers": int(bad.sum()), "rows": len(tr)}, open(OUT / "cleaning_stats.json", "w"))

    keep = ~bad
    models = [fit(X[keep], y[keep], seed=s) for s in SEEDS]
    predict = lambda Xn: np.exp(np.mean([m.predict(Xn) for m in models], axis=0))
    pred = pd.DataFrame({"load_id": va["load_id"], "predicted_rate": predict(build(va, cats)).round(2)})
    tmpl = pd.read_csv(DATA / "validation-predictions-template.csv")
    assert list(tmpl["load_id"]) == list(pred["load_id"]), "ID order mismatch"
    pred.to_csv(ROOT / "validation_predictions.csv", index=False)
    print("\nvalidation predictions:", pred.predicted_rate.describe().round(1).to_dict())

    q = va.groupby("date")["quote_signal"].median()
    d = clean(dec.drop(columns="predicted_rate"))
    d = d.assign(pickup_lat=tr.loc[tr.pickup == "Lexington", "pickup_lat"].iloc[0],
                 pickup_lon=tr.loc[tr.pickup == "Lexington", "pickup_lon"].iloc[0],
                 delivery_lat=tr.loc[tr.delivery == "Fort Wayne", "delivery_lat"].iloc[0],
                 delivery_lon=tr.loc[tr.delivery == "Fort Wayne", "delivery_lon"].iloc[0],
                 quote_signal=d["date"].map(q))
    assert d.quote_signal.notna().all()
    out = dec.copy()
    out["predicted_rate"] = predict(build(d, cats)).round(2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(ROOT / "december-chart-inputs-predicted.csv", index=False)
    print(out.predicted_rate.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
