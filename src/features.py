import numpy as np
import pandas as pd

EARTH_MI = 3958.8
CAT = ["equipment", "pickup", "delivery"]
FEATURES = ["distance", "log_dist", "hav", "dist_ratio", "weight", "equipment",
            "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "quote_signal", "dow"]

def haversine(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, [lat1, lon1, lat2, lon2])
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return EARTH_MI * 2 * np.arcsin(np.sqrt(h))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["weight"] = out["weight"].abs()          
    return out                                   


def build(df: pd.DataFrame, cats: dict) -> pd.DataFrame:
    x = df.copy()
    x["hav"] = haversine(x.pickup_lat, x.pickup_lon, x.delivery_lat, x.delivery_lon)
    x["dist_ratio"] = x["distance"] / x["hav"].clip(lower=1)
    x["log_dist"] = np.log(x["distance"])
    x["dow"] = x["date"].dt.dayofweek
    for c in CAT:
        x[c] = pd.Categorical(x[c], categories=cats[c])
    return x[FEATURES]
