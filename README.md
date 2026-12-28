# OpenBikeSensor - overtaking distances in Vienna

Group project for *Methods and Models in Settlement and Transport Planning* (TU Wien, WS26).

We ride Landstraßer Hauptstraße, Währinger Straße and Nußdorfer Straße with an OpenBikeSensor and check how often cars stay below the legal 1.5 m (§15 StVO). Routes are taken from the KFV 2016 dooring study, so we can roughly compare.

## Setup

```bash
uv sync
```

Then open `obs_evaluation.ipynb` and pick the project's `.venv` as kernel.

## Adding data (PLEASE MIND: This is based on the source code of openbikesensor/OpenBikeSensorFirmware and may not be compatible with the actual csv output of the device!)

1. Copy the CSVs from the OBS SD card into `data/raw/`.
2. Add one line per file to `data/rides.csv`:
   ```
   file,rider,route,date,notes
   nico_20270111.csv,Nico,landstrasser_hauptstrasse,2027-01-11,rain
   ```
   `route` is one of `landstrasser_hauptstrasse`, `waehringer_strasse`, `nussdorfer_strasse`. Leave it empty if a file covers several routes, the notebook assigns them via GPS.
3. Put the 1-5 safety ratings (5 = safest) into `data/ratings.csv`, one line per segment and ride:
   ```
   date,rider,route,segment,rating,comment
   2027-01-11,Nico,landstrasser_hauptstrasse,L2,3,parked delivery van
   ```
4. In the notebook, set `USE_DEMO_DATA = False` and run everything. Tables and plots end up in `results/`.

`USE_DEMO_DATA = True` generates fake rides, only useful to check that the pipeline runs.

## Riding

- Same handlebar offset on the device for everyone (check `OffsetLeft` in the notebook).
- Press the button for **every** overtake, only confirmed ones are counted.
- Keep a similar distance to parked cars/the curb.

## Still open

- Exact route coordinates and segment boundaries (`ROUTES` in the notebook, currently approximate)
- Speed limits per route (needed for H1/H2)

## Files

- `obs_evaluation.ipynb` - analysis
- `obs_tools.py` - CSV reader, route matching, stats helpers
- `data/` - raw tracks, ride list, ratings
