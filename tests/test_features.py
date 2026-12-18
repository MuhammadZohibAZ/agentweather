import numpy as np
import pandas as pd

from agentweather import config, features
from agentweather.aqi import sub_index, us_aqi
from conftest import synthetic_raw


def test_epa_aqi_breakpoints():
    assert sub_index("pm2_5", np.array([9.0]))[0] == 50
    assert sub_index("pm2_5", np.array([35.4]))[0] == 100
    assert round(sub_index("pm2_5", np.array([55.4]))[0]) == 150
    assert sub_index("pm10", np.array([54]))[0] == 50
    df = pd.DataFrame({"pm2_5": [12.0, np.nan], "pm10": [200.0, np.nan]})
    out = us_aqi(df)
    assert out.iloc[0] == round(sub_index("pm10", np.array([200.0]))[0])  # max of sub-indices
    assert np.isnan(out.iloc[1])


def test_wind_roundtrip():
    for d in [0, 45, 90, 180, 270, 359]:
        u, v = features.wind_components(10.0, d)
        assert abs(((features.wind_direction_from_uv(u, v) - d + 180) % 360) - 180) < 1e-6


def test_source_priority_and_aqi_fallback():
    raw = synthetic_raw(48)
    raw["ow_pm2_5"] = np.nan
    raw.loc[raw.index[5], "ow_pm2_5"] = 999.0
    fused = features.fuse(raw)
    assert fused["pm2_5"].iloc[5] == 999.0           # OpenWeather wins when present
    assert fused["pm2_5"].iloc[6] == raw["om_pm2_5"].iloc[6]  # Open-Meteo fills the gap


def test_imputation_is_causal_and_targets_skip_imputed():
    raw = synthetic_raw(24 * 6)
    fused = features.fuse(raw)
    fused.iloc[60:70, fused.columns.get_loc("temperature")] = np.nan   # 10h gap
    filled, long_mask = features.impute(fused)
    # step 1: first 3 missing hours carry the last observed value forward
    assert (filled["temperature"].iloc[60:63] == fused["temperature"].iloc[59]).all()
    # step 2: rest copied from the same hour yesterday
    assert filled["temperature"].iloc[65] == fused["temperature"].iloc[41]
    assert long_mask["temperature"].iloc[65] and not long_mask["temperature"].iloc[61]
    # changing the FUTURE must not change any imputed value (no look-ahead)
    fused2 = fused.copy()
    fused2.iloc[70:, fused2.columns.get_loc("temperature")] += 100
    filled2, _ = features.impute(fused2)
    assert np.allclose(filled["temperature"].iloc[:70], filled2["temperature"].iloc[:70])
    full = features.add_derived(filled)
    t = features.make_targets(full, long_mask)
    assert np.isnan(t["target_temperature"].iloc[65 - 24])   # target would be a guess -> dropped


def test_build_shapes_and_target_shift():
    raw = synthetic_raw(24 * 10)
    feats, targs = features.build(raw)
    assert len(feats) == len(raw) - 24
    assert targs["target_temperature"].isna().sum() == config.HORIZON_H  # newest 24h have no target
    i = 10
    assert np.isclose(targs["target_temperature"].iloc[i], feats["temperature"].iloc[i + 24])
    # rolling features only look backwards
    assert np.isclose(feats["temperature_roll6_mean"].iloc[i], feats["temperature"].iloc[i - 5:i + 1].mean())
    assert all(c == c.lower() for c in feats.columns)  # Hopsworks requires lowercase names
