# Spray & Fertilizer Drift Checker

Standalone Streamlit app with four tabs:

1. **Photo advisor** - upload a leaf/crop photo, get likely pest, disease or nutrient issues with confidence levels and what to check in the field (needs an Anthropic API key, entered in the sidebar). A foliar nutrient reference table is included.
2. **Sample demo** - pick a built-in sample (wheat yellow rust, cotton leaf curl virus, rice zinc/khaira, sugarcane red rot, maize nitrogen, plus a healthy leaf and a few generic cases). Crop, stage and field notes are pre-filled and pre-written example advice shows with no upload or API key; add a key for a live analysis of the same image. Drop real photos into a `samples/` folder next to `app.py` (`wheat_rust.jpg`, `cotton_clcv.jpg`, `rice_zinc.jpg`, `sugarcane_red_rot.jpg`, `maize_nitrogen.jpg`) and the app uses them; otherwise it draws simple illustrations (not real photos).
3. **Spray window** - hourly forecast from Open-Meteo (no key needed) rated Good / Marginal / No for the next 48 hours, with best windows and application tips.
4. **Tank-mix calculator** - total water, product and per-tank amounts from your label rate and sprayer calibration.

## Run

    pip install -r requirements.txt
    streamlit run app.py

## Spray gate rules (edit in `rate_hour`)

| Factor | Good | Marginal | No |
|---|---|---|---|
| Wind | 3-10 km/h | 10-15 km/h or under 3 (inversion risk) | over 15 km/h or gusts over 25 |
| Temperature | 5-30 C | 30-35 C or under 5 | over 35 C |
| Humidity | 40% or more | 30-40% | under 30% |
| Rain | under 30% chance | 30-50% | 50% or more, or rain forecast |

## Notes

- Advisory only. Photo diagnosis is uncertain; pesticide products and rates must follow the registered label and local agriculture department advice.
- Default location is set in the sidebar; change latitude/longitude to your field.
