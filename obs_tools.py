"""Helpers for reading and evaluating OpenBikeSensor (OBS) CSV tracks.

Format reference (OBSDataFormat=2, as written by the OBS firmware to the SD card):
  line 1  : URL-encoded metadata, e.g.
            OBSDataFormat=2&OBSFirmwareVersion=...&OffsetLeft=30&OffsetRight=30&TimeZone=UTC&...
  line 2  : header, ';'-separated:
            Date;Time;Millis;Comment;Latitude;Longitude;Altitude;Course;Speed;HDOP;Satellites;
            BatteryLevel;Left;Right;Confirmed;Marked;Invalid;InsidePrivacyArea;Factor;Measurements;
            Tms1;Lus1;Rus1;...;TmsN;LusN;RusN
  rows    : one row per measurement interval (~1 s)

Semantics (from firmware src/writer.cpp, src/OpenBikeSensorFirmware.cpp and the portal importer):
  Date/Time   dd.mm.yyyy / HH:MM:SS, in the time zone given by metadata TimeZone (normally UTC)
  Left/Right  distance in cm, *already corrected* by OffsetLeft/OffsetRight (i.e. measured from
              the configured handlebar end). Empty or 999 = no valid reading.
  Speed       km/h (GPS), Course in degrees (0 = north, clockwise)
  Confirmed   0 = not confirmed; >0 = the button was pressed and this row carries a confirmed
              overtaking event (value = 1 + index of the raw measurement). The firmware writes one
              row per confirmed value; the confirmed distance is put into the LEFT column.
  Lus*/Rus*   raw echo durations in microseconds (distance_cm = us / Factor, Factor = 58).
"""

from __future__ import annotations

import io
import math
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

LOCAL_TZ = "Europe/Vienna"
NO_READING_CM = 999
GPS_UTC_LEAP_SECONDS = 18
EARTH_RADIUS_M = 6_371_000.0

BASE_COLUMNS = [
    "Date", "Time", "Millis", "Comment", "Latitude", "Longitude", "Altitude", "Course",
    "Speed", "HDOP", "Satellites", "BatteryLevel", "Left", "Right", "Confirmed", "Marked",
    "Invalid", "InsidePrivacyArea", "Factor", "Measurements",
]


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------
def read_obs_csv(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read one OBS CSV file. Returns (measurements DataFrame, metadata dict)."""
    path = Path(path)
    raw = path.read_bytes().decode("utf-8", errors="replace")
    lines = raw.splitlines()
    if not lines:
        raise ValueError(f"{path.name}: empty file")

    metadata: dict = {}
    first = lines[0].strip()
    if "=" in first and ";" not in first:  # format v2: metadata line
        metadata = {k: v[0] for k, v in urllib.parse.parse_qs(first).items()}
        body = "\n".join(lines[1:])
    else:  # older formats (1.x) start directly with the header
        body = "\n".join(lines)

    header = body.split("\n", 1)[0].split(";")
    usecols = [c for c in BASE_COLUMNS if c in header]
    df = pd.read_csv(
        io.StringIO(body), sep=";", usecols=usecols, dtype=str,
        on_bad_lines="skip", engine="python",
    )

    # --- time ---------------------------------------------------------------------
    t = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d.%m.%Y %H:%M:%S", errors="coerce")
    tz = metadata.get("TimeZone", "UTC")
    if tz == "GPS":
        t = t - pd.Timedelta(seconds=GPS_UTC_LEAP_SECONDS)
    df["time"] = t.dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)

    # --- numeric fields -----------------------------------------------------------
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    df["lat"] = num("Latitude")
    df["lon"] = num("Longitude")
    df.loc[(df["lat"] == 0) & (df["lon"] == 0), ["lat", "lon"]] = np.nan
    df["speed_kmh"] = num("Speed")
    df["course_deg"] = num("Course")
    df["hdop"] = num("HDOP")
    df["satellites"] = num("Satellites")
    for side in ("Left", "Right"):
        cm = num(side)
        cm = cm.where((cm > 0) & (cm < NO_READING_CM))
        df[f"{side.lower()}_m"] = cm / 100.0
    df["confirmed"] = num("Confirmed").fillna(0).astype(int) > 0
    df["marked"] = num("Marked").fillna(0).astype(int) > 0 if "Marked" in df else False
    df["invalid"] = num("Invalid").fillna(0).astype(int) > 0 if "Invalid" in df else False
    df["in_privacy_area"] = (
        num("InsidePrivacyArea").fillna(0).astype(int) > 0 if "InsidePrivacyArea" in df else False
    )

    keep = ["time", "lat", "lon", "speed_kmh", "course_deg", "hdop", "satellites",
            "left_m", "right_m", "confirmed", "marked", "invalid", "in_privacy_area"]
    out = df[keep].copy()
    out = out.dropna(subset=["time"]).sort_values("time", kind="stable").reset_index(drop=True)
    out["file"] = path.name
    return out, metadata


def load_rides(rides_csv: str | Path, raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every file listed in rides.csv and attach rider/route metadata.

    rides.csv columns: file, rider, route, date, notes (route may be empty -> auto-assign).
    Returns (all measurements, per-file metadata table).
    """
    raw_dir = Path(raw_dir)
    rides = pd.read_csv(rides_csv, dtype=str).fillna("")
    frames, metas = [], []
    for i, r in rides.iterrows():
        p = raw_dir / r["file"]
        if not p.exists():
            print(f"[warn] listed in rides.csv but not found: {p}")
            continue
        m, meta = read_obs_csv(p)
        m["ride_id"] = f"R{i + 1:02d}"
        m["rider"] = r.get("rider", "")
        m["route_hint"] = r.get("route", "")
        frames.append(m)
        metas.append({"ride_id": f"R{i + 1:02d}", "file": r["file"], "rider": r.get("rider", ""),
                      "rows": len(m), **{k: meta.get(k) for k in (
                          "OBSDataFormat", "OBSFirmwareVersion", "DeviceId",
                          "OffsetLeft", "OffsetRight", "TimeZone", "PrivacyLevelApplied")}})
    if not frames:
        raise FileNotFoundError("no OBS files loaded - check rides.csv and the raw data folder")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(metas)


# --------------------------------------------------------------------------------------
# Route geometry: project GPS points onto a straight route line start -> end
# --------------------------------------------------------------------------------------
@dataclass
class Route:
    name: str
    start: tuple[float, float]           # (lat, lon)
    end: tuple[float, float]             # (lat, lon)
    segment_names: list[str] = field(default_factory=list)
    segment_breaks_m: list[float] | None = None   # inner breakpoints along the route, metres
    attrs: dict = field(default_factory=dict)

    def _xy(self, lat, lon):
        lat0 = math.radians((self.start[0] + self.end[0]) / 2)
        x = np.radians(np.asarray(lon) - self.start[1]) * EARTH_RADIUS_M * math.cos(lat0)
        y = np.radians(np.asarray(lat) - self.start[0]) * EARTH_RADIUS_M
        return x, y

    @property
    def length_m(self) -> float:
        x, y = self._xy(self.end[0], self.end[1])
        return float(math.hypot(x, y))

    @property
    def bearing_deg(self) -> float:
        x, y = self._xy(self.end[0], self.end[1])
        return (math.degrees(math.atan2(x, y)) + 360) % 360

    def project(self, lat, lon):
        """Return (along_m, cross_m) for points relative to the start -> end line."""
        ex, ey = self._xy(self.end[0], self.end[1])
        L = math.hypot(ex, ey)
        ux, uy = ex / L, ey / L
        px, py = self._xy(lat, lon)
        along = px * ux + py * uy
        cross = np.abs(px * uy - py * ux)
        return along, cross

    def breaks(self) -> list[float]:
        n = max(len(self.segment_names), 1)
        if self.segment_breaks_m:
            inner = list(self.segment_breaks_m)
        else:
            inner = [self.length_m * k / n for k in range(1, n)]
        return [-np.inf] + inner + [np.inf]

    def segment_of(self, along_m):
        names = self.segment_names or ["S1"]
        return pd.cut(pd.Series(along_m), bins=self.breaks(), labels=names, ordered=False)


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def assign_routes(m: pd.DataFrame, routes: dict[str, Route], max_cross_m: float = 60.0,
                  end_tolerance_m: float = 40.0) -> pd.DataFrame:
    """Attach route, along-distance, segment, direction and pass id to every measurement.

    A point belongs to a route if it is within `max_cross_m` of the route line and between its
    endpoints (± end_tolerance_m). If rides.csv gives a route hint, only that route is considered.
    """
    m = m.copy()
    m["route"], m["along_m"], m["cross_m"], m["segment"] = None, np.nan, np.nan, None
    for rname, r in routes.items():
        along, cross = r.project(m["lat"].to_numpy(), m["lon"].to_numpy())
        ok = (cross <= max_cross_m) & (along >= -end_tolerance_m) & (along <= r.length_m + end_tolerance_m)
        hint_ok = (m["route_hint"] == "") | (m["route_hint"] == rname)
        better = ok & hint_ok & (m["route"].isna() | (cross < m["cross_m"].fillna(np.inf)))
        m.loc[better, "route"] = rname
        m.loc[better, "along_m"] = along[better]
        m.loc[better, "cross_m"] = cross[better]
    for rname, r in routes.items():
        sel = m["route"] == rname
        if sel.any():
            m.loc[sel, "segment"] = r.segment_of(m.loc[sel, "along_m"].to_numpy()).astype(str).to_numpy()

    # direction: sign of movement along the route (smoothed), fallback to GPS course
    m["direction"] = None
    m = m.sort_values(["ride_id", "time"], kind="stable")
    for (ride, rname), g in m[m["route"].notna()].groupby(["ride_id", "route"]):
        d_along = g["along_m"].diff().rolling(5, center=True, min_periods=1).mean()
        bearing = routes[rname].bearing_deg
        by_course = np.cos(np.radians(g["course_deg"] - bearing))
        sign = np.sign(d_along.fillna(0)).where(d_along.abs() > 0.5, np.sign(by_course))
        sign = sign.replace(0, np.nan).ffill().bfill()
        m.loc[g.index, "direction"] = np.where(sign >= 0, "outbound", "inbound")

    # pass id: a new pass starts when route/direction changes or after a gap > 120 s
    m["pass_id"] = None
    on = m[m["route"].notna()]
    new_pass = (
        (on["ride_id"] != on["ride_id"].shift())
        | (on["route"] != on["route"].shift())
        | (on["direction"] != on["direction"].shift())
        | (on["time"].diff() > pd.Timedelta(seconds=120))
    )
    m.loc[on.index, "pass_id"] = on["ride_id"] + "_P" + new_pass.cumsum().astype(str).str.zfill(3)
    return m.sort_index()


def ridden_km(m: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Kilometres ridden on routes (sum of GPS step lengths within each pass)."""
    on = m[m["pass_id"].notna()].sort_values(["pass_id", "time"])
    step = haversine_m(on["lat"], on["lon"], on.groupby("pass_id")["lat"].shift(),
                       on.groupby("pass_id")["lon"].shift())
    on = on.assign(step_m=np.where(step < 100, step, 0))  # drop GPS jumps
    return (on.groupby(by)["step_m"].sum() / 1000).rename("km").reset_index()


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def summarize_overtakes(ev: pd.DataFrame, by: list[str], threshold_m: float = 1.5) -> pd.DataFrame:
    rows = []
    for key, g in ev.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        d = g["distance_m"].dropna()
        k, n = int((d < threshold_m).sum()), len(d)
        lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
        if n >= 2:
            ci = stats.bootstrap((d.to_numpy(),), np.median, n_resamples=5000,
                                 method="percentile", random_state=0).confidence_interval
            mlo, mhi = ci.low, ci.high
        else:
            mlo, mhi = np.nan, np.nan
        rows.append({**dict(zip(by, key)), "n_overtakes": n,
                     "median_m": d.median() if n else np.nan, "median_ci_lo": mlo, "median_ci_hi": mhi,
                     "mean_m": d.mean() if n else np.nan, "min_m": d.min() if n else np.nan,
                     f"n_below_{threshold_m}": k, "share_below": k / n if n else np.nan,
                     "share_ci_lo": lo, "share_ci_hi": hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Synthetic demo data (only for testing the notebook before real data exists)
# --------------------------------------------------------------------------------------
def write_demo_files(routes: dict[str, Route], out_dir: str | Path, seed: int = 42) -> pd.DataFrame:
    """Write fake OBS CSV files in the real firmware format plus a matching rides.csv/ratings.csv.

    The numbers are invented. Use only to check that the notebook runs.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    true_median = {"landstrasser_hauptstrasse": 1.55, "waehringer_strasse": 1.40, "nussdorfer_strasse": 1.05}
    n_meas = 3
    meta = ("OBSDataFormat=2&OBSFirmwareVersion=v0.21.0&HardwareType=OBSClassic&DeviceId=demo&"
            f"DataPerMeasurement=3&MaximumMeasurementsPerLine={n_meas}&OffsetLeft=30&OffsetRight=30&"
            "NumberOfDefinedPrivacyAreas=0&TrackId=demo&PrivacyLevelApplied=NoPrivacy&"
            "MaximumValidFlightTimeMicroseconds=18560&BluetoothEnabled=0&PresetId=default&TimeZone=UTC&"
            "DistanceSensorsUsed=HC-SR04/JSN-SR04T")
    header = ";".join(BASE_COLUMNS + [f"{p}{i}" for i in range(1, n_meas + 1) for p in ("Tms", "Lus", "Rus")])
    rides, ratings = [], []
    day = pd.Timestamp("2027-01-11 07:30", tz="UTC")
    for rider_i, rider in enumerate(["Nico", "Zarek"]):
        for d in range(2):
            for rname, r in routes.items():
                t0 = day + pd.Timedelta(days=d + 2 * rider_i, minutes=40 * list(routes).index(rname))
                rows, t = [], t0
                for rep in range(2):
                    for direction in (1, -1):
                        n_steps = int(r.length_m / 4.5)
                        for s in range(n_steps):
                            f = s / n_steps if direction == 1 else 1 - s / n_steps
                            lat = r.start[0] + f * (r.end[0] - r.start[0]) + rng.normal(0, 2e-5)
                            lon = r.start[1] + f * (r.end[1] - r.start[1]) + rng.normal(0, 2e-5)
                            course = (r.bearing_deg + (0 if direction == 1 else 180)) % 360
                            left = int(rng.uniform(150, 400)) if rng.random() < 0.6 else ""
                            right = int(rng.uniform(40, 120))
                            conf = 0
                            if rng.random() < 0.06:
                                left = int(max(0.3, rng.normal(true_median[rname], 0.35)) * 100)
                                conf = 1
                            tl = t.tz_convert("UTC")
                            rows.append(";".join(map(str, [
                                tl.strftime("%d.%m.%Y"), tl.strftime("%H:%M:%S"), int((t - t0).total_seconds() * 1000), "",
                                f"{lat:.6f}", f"{lon:.6f}", "180.0", f"{course:.2f}", f"{rng.uniform(15, 22):.2f}",
                                "1.10", 9, "3.95", left, right, conf, 0, 0, 0, 58, n_meas,
                                *[v for i in range(n_meas) for v in (i * 300, int(right) * 58 if right else "", "")],
                            ])))
                            t += pd.Timedelta(seconds=1)
                        t += pd.Timedelta(seconds=60)
                fname = f"{rider.lower()}_{rname}_{t0.strftime('%Y%m%d')}.csv"
                (out_dir / "raw" / fname).write_text(meta + "\n" + header + "\n" + "\n".join(rows) + "\n")
                rides.append({"file": fname, "rider": rider, "route": rname,
                              "date": t0.strftime("%Y-%m-%d"), "notes": "DEMO DATA"})
                for seg_i, seg in enumerate(r.segment_names):
                    base = {"landstrasser_hauptstrasse": 4, "waehringer_strasse": 3, "nussdorfer_strasse": 2}[rname]
                    ratings.append({"date": t0.strftime("%Y-%m-%d"), "rider": rider, "route": rname,
                                    "segment": seg, "rating": int(np.clip(base + rng.integers(-1, 2), 1, 5)),
                                    "comment": ""})
    pd.DataFrame(rides).to_csv(out_dir / "rides.csv", index=False)
    pd.DataFrame(ratings).to_csv(out_dir / "ratings.csv", index=False)
    return pd.DataFrame(rides)
