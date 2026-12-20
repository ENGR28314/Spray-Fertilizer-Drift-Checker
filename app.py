"""Spray & Fertilizer Drift Checker
Photo-based crop advisor + weather gate for spraying.

Run:  streamlit run app.py
"""
import base64
import json
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Spray & Fertilizer Drift Checker", page_icon="🌾", layout="wide")

CROPS = ["Wheat", "Cotton", "Rice", "Sugarcane", "Maize", "Other"]
STAGES = ["Germination / seedling", "Vegetative", "Flowering / boll / tillering", "Grain fill / maturity"]
SPRAY_TYPES = ["Pesticide / fungicide / herbicide", "Foliar fertilizer"]

# Widely used foliar nutrient concentration ranges (% w/v). Always confirm locally.
FOLIAR_GUIDE = pd.DataFrame(
    [
        ["Nitrogen (urea)", "1 - 2 %", "10-20 g per litre", "Pale, uniformly yellow older leaves"],
        ["Zinc (zinc sulphate 21%)", "0.3 - 0.5 %", "3-5 g per litre", "Interveinal striping, stunted growth (e.g. rice khaira, wheat)"],
        ["Potassium (potassium nitrate / SOP)", "1 - 2 %", "10-20 g per litre", "Yellow, scorched leaf margins"],
        ["Boron (borax / solubor)", "0.1 - 0.2 %", "1-2 g per litre", "Poor flowering/boll set, brittle new growth"],
        ["Iron (ferrous sulphate)", "0.5 %", "5 g per litre", "Yellowing of young leaves, veins stay green"],
    ],
    columns=["Nutrient", "Typical foliar strength", "Per litre of water", "Typical visual sign"],
)

# ----------------------------------------------------------------- weather --

@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather(lat: float, lon: float) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_gusts_10m,"
        "precipitation_probability,precipitation",
        "forecast_days": 3,
        "timezone": "auto",
        "wind_speed_unit": "kmh",
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    return df


def rate_hour(temp, rh, wind, gust, pop, precip, hour):
    """Return (score, reasons). score: 2 = good, 1 = marginal, 0 = do not spray."""
    score, reasons = 2, []

    def worsen(to, why):
        nonlocal score
        score = min(score, to)
        reasons.append(why)

    if wind > 15 or gust > 25:
        worsen(0, f"Wind {wind:.0f} km/h (gusts {gust:.0f}) - high drift risk")
    elif wind > 10:
        worsen(1, f"Wind {wind:.0f} km/h - use coarse droplets, low boom")
    elif wind < 3:
        why = "Calm air - inversion risk, fine droplets can hang and drift"
        worsen(1 if not (hour >= 18 or hour <= 7) else 1, why)

    if temp > 35:
        worsen(0, f"Heat {temp:.0f} C - rapid evaporation and crop stress")
    elif temp > 30:
        worsen(1, f"Warm {temp:.0f} C - evaporation losses rising")
    elif temp < 5:
        worsen(1, f"Cold {temp:.0f} C - poor uptake, frost/leaf-wetness risk")

    if rh < 30:
        worsen(0, f"Humidity {rh:.0f}% - droplets evaporate before landing")
    elif rh < 40:
        worsen(1, f"Humidity {rh:.0f}% - low")

    if precip > 0.1 or pop >= 50:
        worsen(0, f"Rain likely (prob {pop:.0f}%) - wash-off")
    elif pop >= 30:
        worsen(1, f"Rain chance {pop:.0f}%")

    return score, reasons


def rate_forecast(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in df.iterrows():
        s, why = rate_hour(
            r["temperature_2m"], r["relative_humidity_2m"], r["wind_speed_10m"],
            r["wind_gusts_10m"], r["precipitation_probability"] or 0, r["precipitation"] or 0,
            r["time"].hour,
        )
        out.append({"score": s, "reasons": "; ".join(why) if why else "Conditions favourable"})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def best_windows(rated: pd.DataFrame, now: datetime, hours_ahead: int = 48):
    r = rated[(rated["time"] >= pd.Timestamp(now).floor("h")) & (rated["time"] < pd.Timestamp(now) + pd.Timedelta(hours=hours_ahead))]
    good = r[r["score"] == 2]
    windows, start, prev = [], None, None
    for t in good["time"]:
        if start is None:
            start = prev = t
        elif t - prev == pd.Timedelta(hours=1):
            prev = t
        else:
            windows.append((start, prev + pd.Timedelta(hours=1)))
            start = prev = t
    if start is not None:
        windows.append((start, prev + pd.Timedelta(hours=1)))
    return windows

# ------------------------------------------------------------ photo advice --

SYSTEM_PROMPT = """You are an agronomy assistant for farmers in Pakistan. Look at the crop photo and
return ONLY a JSON object with these keys:
{
 "likely_issues": [{"name": str, "type": "pest|disease|nutrient|water/heat stress|weed|unclear",
                    "confidence": "low|medium|high", "evidence": str}],
 "nutrient_note": str,
 "what_to_check_in_field": [str],
 "treatment_guidance": str,
 "see_expert": bool
}
Rules: photo-only diagnosis is uncertain, so never claim certainty. Do not invent pesticide brand
names or exact pesticide doses; say 'use the registered product and the rate on its label, confirm
with the local agriculture extension office'. For nutrient problems you may mention typical foliar
strengths as ranges. Keep it short and practical."""


def diagnose(image_bytes: bytes, media_type: str, crop: str, stage: str, notes: str, api_key: str):
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    b64 = base64.b64encode(image_bytes).decode()
    msg = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1200,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                {"type": "text", "text": f"Crop: {crop}. Growth stage: {stage}. Farmer notes: {notes or 'none'}."},
            ],
        }],
    )
    text = msg.content[0].text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    return json.loads(text[text.find("{"): text.rfind("}") + 1])

# --------------------------------------------------------------------- UI --

st.title("🌾 Spray & Fertilizer Drift Checker")
st.caption("Photo advisor for likely crop problems, plus a weather gate that warns against spraying in wind or heat.")

with st.sidebar:
    st.header("Field setup")
    crop = st.selectbox("Crop", CROPS)
    stage = st.selectbox("Growth stage", STAGES)
    spray_type = st.selectbox("What are you applying?", SPRAY_TYPES)
    st.subheader("Location")
    lat = st.number_input("Latitude", value=32.10, format="%.4f")
    lon = st.number_input("Longitude", value=74.88, format="%.4f")
    st.subheader("Photo analysis (optional)")
    api_key = st.text_input("Anthropic API key", type="password", help="Only used for the photo analysis tab. Not stored.")
    st.info("Advisory tool only. Confirm diagnosis and rates with your local agriculture extension office and the product label.")

tab1, tab2, tab3 = st.tabs(["📷 Photo advisor", "🌬️ Spray window", "🧮 Tank-mix calculator"])

# ---- Tab 1
with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        up = st.file_uploader("Upload a clear photo of the affected leaf/plant", type=["jpg", "jpeg", "png", "webp"])
        notes = st.text_area("Anything else? (spots, insects seen, when it started, recent sprays)")
        if up:
            st.image(up, use_container_width=True)
    with c2:
        if up and st.button("Analyse photo", type="primary"):
            if not api_key:
                st.warning("Enter an API key in the sidebar to analyse the photo, or use the symptom table below.")
            else:
                try:
                    with st.spinner("Analysing..."):
                        res = diagnose(up.getvalue(), up.type, crop, stage, notes, api_key)
                    st.subheader("Likely issues")
                    for i in res.get("likely_issues", []):
                        st.markdown(f"**{i['name']}** ({i['type']}) - confidence: *{i['confidence']}*  \n{i['evidence']}")
                    if res.get("nutrient_note"):
                        st.markdown(f"**Nutrients:** {res['nutrient_note']}")
                    if res.get("what_to_check_in_field"):
                        st.markdown("**Check in the field:**")
                        for x in res["what_to_check_in_field"]:
                            st.markdown(f"- {x}")
                    st.markdown(f"**Treatment guidance:** {res.get('treatment_guidance', '')}")
                    if res.get("see_expert"):
                        st.warning("Get this confirmed by an agriculture officer before treating.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not analyse the photo: {e}")
        st.caption("Photo diagnosis can be wrong. Treat results as a prompt to inspect the field, not a prescription.")
    st.subheader("Foliar nutrient reference (typical ranges)")
    st.dataframe(FOLIAR_GUIDE, hide_index=True, use_container_width=True)
    st.caption("For pesticides, always use a registered product at the label rate.")

# ---- Tab 2
with tab2:
    try:
        wx = fetch_weather(lat, lon)
        rated = rate_forecast(wx)
        now = datetime.now()
        cur = rated[rated["time"] >= pd.Timestamp(now).floor("h")].iloc[0]
        label = {2: ("✅ Spray now", "success"), 1: ("⚠️ Marginal - take precautions", "warning"), 0: ("⛔ Don't spray now", "error")}[int(cur["score"])]
        getattr(st, label[1])(f"**{label[0]}**  \n{cur['reasons']}")

        m = st.columns(4)
        m[0].metric("Wind", f"{cur['wind_speed_10m']:.0f} km/h", f"gust {cur['wind_gusts_10m']:.0f}", delta_color="off")
        m[1].metric("Temperature", f"{cur['temperature_2m']:.0f} °C")
        m[2].metric("Humidity", f"{cur['relative_humidity_2m']:.0f} %")
        m[3].metric("Rain chance", f"{cur['precipitation_probability']:.0f} %")

        wins = best_windows(rated, now)
        st.subheader("Best spray windows (next 48 h)")
        if wins:
            for a, b in wins:
                st.markdown(f"- **{a:%a %d %b, %H:%M} - {b:%H:%M}**")
        else:
            st.markdown("No fully favourable window in the next 48 hours. Check the marginal hours below and wait.")

        view = rated[(rated["time"] >= pd.Timestamp(now).floor("h")) & (rated["time"] < pd.Timestamp(now) + pd.Timedelta(hours=48))].copy()
        view["Verdict"] = view["score"].map({2: "Good", 1: "Marginal", 0: "No"})
        st.line_chart(view.set_index("time")[["wind_speed_10m", "wind_gusts_10m", "temperature_2m"]])
        st.dataframe(
            view[["time", "Verdict", "wind_speed_10m", "wind_gusts_10m", "temperature_2m", "relative_humidity_2m", "precipitation_probability", "reasons"]]
            .rename(columns={"wind_speed_10m": "Wind km/h", "wind_gusts_10m": "Gust km/h", "temperature_2m": "Temp C",
                             "relative_humidity_2m": "RH %", "precipitation_probability": "Rain %", "reasons": "Why"}),
            hide_index=True, use_container_width=True,
        )
        tips = [
            "Use coarse or medium droplets and keep the boom low in breezy conditions.",
            "Keep a buffer from neighbouring crops, orchards, water channels and homes.",
            "Avoid spraying when dew is heavy or rain is expected within a few hours (check the product label).",
        ]
        if spray_type.startswith("Foliar"):
            tips.append("Foliar fertilizer scorches leaves in heat: prefer early morning or late afternoon and stay at or below recommended strengths.")
        else:
            tips.append("Wear protective equipment and never spray against the wind direction towards yourself.")
        st.subheader("Tips")
        for t in tips:
            st.markdown(f"- {t}")
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the forecast: {e}")

# ---- Tab 3
with tab3:
    st.markdown("Work out how much product and water to mix. Use the **label rate** of your product.")
    a, b, c = st.columns(3)
    area = a.number_input("Field area (acres)", min_value=0.1, value=5.0, step=0.5)
    vol = b.number_input("Spray volume (litres per acre)", min_value=10.0, value=100.0, step=10.0, help="From your sprayer calibration or the label.")
    rate = c.number_input("Label rate (product per acre, g or ml)", min_value=0.0, value=250.0, step=10.0)
    tank = st.number_input("Sprayer tank size (litres)", min_value=5.0, value=16.0, step=1.0)
    total_water = area * vol
    total_product = area * rate
    tanks = total_water / tank
    per_tank = total_product / tanks
    st.metric("Total water", f"{total_water:,.0f} L")
    st.metric("Total product", f"{total_product:,.0f} g/ml")
    st.metric("Tanks needed", f"{tanks:.1f}")
    st.success(f"Per {tank:.0f} L tank: add about **{per_tank:,.0f} g/ml** of product.")
    if spray_type.startswith("Foliar"):
        pct = st.number_input("Or: target foliar strength (% w/v)", min_value=0.0, value=1.0, step=0.1)
        st.info(f"{pct}% means {pct*10:.1f} g of fertilizer per litre, or {pct*10*tank:,.0f} g per {tank:.0f} L tank.")

st.divider()
st.caption("Built by Engr. Syed Hassan Iqbal Shah (ELECT/28314) | Advisory only, not a substitute for local agricultural extension advice. Weather: Open-Meteo.")
