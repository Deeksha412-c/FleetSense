# FleetSense — First-Time User Guide (D-2.2)

## Live links

- **Prediction API (Render):** https://fleetsense-api-d2pu.onrender.com
- **Interactive OpenAPI / Swagger UI:** https://fleetsense-api-d2pu.onrender.com/docs
- **Operations Dashboard (Streamlit):** `<Streamlit Community Cloud URL — add link before submission>`

*(Render free-tier instances sleep after inactivity. If the first request hangs briefly, wait a few seconds for it to wake up.)*

## Quick API walkthrough (3 zones, shifts, and districts)

1. **Check health & release version:**
   - https://fleetsense-api-d2pu.onrender.com/health
   - https://fleetsense-api-d2pu.onrender.com/version *(shows `model_version: "v2.0.0"`, `mlflow_run_id`, `shifts_enabled: true`, and backtest interval coverage)*
2. **List taxi zones (`265`) and courier districts (`11`):**
   - https://fleetsense-api-d2pu.onrender.com/zones
   - https://fleetsense-api-d2pu.onrender.com/districts
3. **Request a 7-day hourly forecast (`168` hours + `42` shifts + rolled-up `district_view`):**
   - Midtown Center (`161`): https://fleetsense-api-d2pu.onrender.com/forecasts/161
   - JFK Airport (`132`): https://fleetsense-api-d2pu.onrender.com/forecasts/132
   - Upper East Side South (`237`): https://fleetsense-api-d2pu.onrender.com/forecasts/237
4. **Request 4-hour operational shifts with 80% prediction intervals (CR-2):**
   - Zone shifts: https://fleetsense-api-d2pu.onrender.com/forecasts/161/shifts
   - District shifts: https://fleetsense-api-d2pu.onrender.com/forecasts/districts/manhattan_midtown/shifts
5. **Request the courier-district view (FR-2.08):**
   - https://fleetsense-api-d2pu.onrender.com/forecasts/districts/manhattan_midtown *(includes rolled-up `district_hourly[]`, `zones[]` breakdown, and `shifts[]`)*
   - Add `?include_zones=false&include_shifts=false` for a compact district-only payload.

## Using `/docs` in a browser

1. Open https://fleetsense-api-d2pu.onrender.com/docs.
2. Click any endpoint (e.g., `GET /forecasts/{zone_id}` or `GET /forecasts/{zone_id}/shifts`).
3. Click **Try it out**, enter a `zone_id` (e.g., `161`, `132`, or `237`), and click **Execute**.

## Reading forecasts responsibly

- Every prediction is returned beside `baseline_trips` (`seasonal_naive_168h`).
- Check the `warnings` array for sparse, zero-trip (`103`, `104`, `110`), or non-geographic (`264`, `265`) zones.
- Read [model-card.md](model-card.md) Section 5 (*When NOT to Trust the Forecast*) before acting on holiday weeks, extreme weather, or high-volume 80% intervals.
