"""Spray & Fertilizer Drift Checker
Photo-based crop advisor + weather gate for spraying.

Run:  streamlit run app.py
"""
import base64
import io
import json
import math
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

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

# ------------------------------------------------------- built-in samples --
# Samples are drawn in code (no extra files needed). They are illustrations, not real field photos.

SAMPLES = {
    "Wheat - Yellow (stripe) rust": {
        "kind": "rust", "file": "samples/wheat_rust.jpg", "crop": "Wheat", "stage": "Flowering / boll / tillering",
        "notes": "Yellow-orange stripes running along leaf veins on upper leaves.",
        "result": {
            "likely_issues": [{"name": "Yellow (stripe) rust - fungal disease", "type": "disease", "confidence": "medium",
                               "evidence": "Yellow-orange pustules in stripes along the veins of upper leaves, typical of stripe rust in cool, humid weather."}],
            "nutrient_note": "Not a nutrient problem.",
            "what_to_check_in_field": ["Check the flag leaf and the leaf below in several parts of the field",
                                       "Rub a leaf: yellow-orange powder on your fingers suggests rust spores",
                                       "Note which varieties are affected; cool nights with dew or fog favour spread"],
            "treatment_guidance": "Rust spreads fast, so act early once confirmed. Use a registered fungicide for rust at the rate on its label, confirm the product and timing with the local agriculture extension office, and spray in calm, dry conditions. Consider resistant varieties next season.",
            "see_expert": True,
        },
    },
    "Cotton - Leaf curl virus (CLCuV)": {
        "kind": "curl", "file": "samples/cotton_clcv.jpg", "crop": "Cotton", "stage": "Vegetative",
        "notes": "Upward curling leaves with thickened dark veins.",
        "result": {
            "likely_issues": [{"name": "Cotton leaf curl virus disease", "type": "disease", "confidence": "medium",
                               "evidence": "Upward leaf curling with thickened dark veins, a typical sign of whitefly-transmitted leaf curl virus."}],
            "nutrient_note": "Not a nutrient problem.",
            "what_to_check_in_field": ["Count whiteflies on leaf undersides", "Check whether infection spreads from field edges, weeds or neighbouring fields", "Note the variety and sowing date"],
            "treatment_guidance": "A virus cannot be cured with a fungicide or foliar fertilizer, so do not spray for the virus itself. Management targets the whitefly vector: scout, control whiteflies only above threshold with a registered product at the label rate, remove badly infected young plants, control weeds, and use tolerant varieties with timely sowing. Confirm with extension staff.",
            "see_expert": True,
        },
    },
    "Rice - Zinc deficiency (khaira)": {
        "kind": "ricezinc", "file": "samples/rice_zinc.jpg", "crop": "Rice", "stage": "Vegetative",
        "notes": "Reddish-brown dusty spots and yellowing on lower leaves after transplanting.",
        "result": {
            "likely_issues": [{"name": "Zinc deficiency (khaira)", "type": "nutrient", "confidence": "medium",
                               "evidence": "Rusty-brown dusty spots and yellowing on lower and middle leaves soon after transplanting, often patchy."}],
            "nutrient_note": "Foliar zinc sulphate at about 0.3-0.5% is a typical quick correction; soil zinc is the main long-term fix. Confirm with a soil test or extension advice.",
            "what_to_check_in_field": ["Is it patchy, worse in alkaline or recently levelled soil?", "Do new leaves stay small with spots spreading upward?", "Was zinc applied at or before transplanting?"],
            "treatment_guidance": "Correct early with zinc as advised locally and repeat only if recommended. Spray in cool hours and do not exceed the recommended strength.",
            "see_expert": False,
        },
    },
    "Sugarcane - Red rot": {
        "kind": "redrot", "file": "samples/sugarcane_red_rot.jpg", "crop": "Sugarcane", "stage": "Vegetative",
        "notes": "Reddish lesions along the leaf midrib and yellowing.",
        "result": {
            "likely_issues": [{"name": "Red rot (Colletotrichum falcatum)", "type": "disease", "confidence": "low",
                               "evidence": "Reddish lesions along the leaf midrib with yellowing can indicate red rot, but the reliable sign is inside the stalk, not the leaf."}],
            "nutrient_note": "Not primarily a nutrient problem.",
            "what_to_check_in_field": ["Split a few affected canes lengthwise: red tissue with white cross-bands supports red rot", "Check whether the top leaves and crown are drying", "Note the variety; susceptibility differs a lot"],
            "treatment_guidance": "Sprays do not cure red rot. Management is removing affected clumps and trash, using healthy disease-free seed cane and resistant varieties, and not ratooning infected fields. Get stalk-split confirmation from sugarcane research or extension staff before acting.",
            "see_expert": True,
        },
    },
    "Maize - Nitrogen deficiency": {
        "kind": "maizen", "file": "samples/maize_nitrogen.jpg", "crop": "Maize", "stage": "Vegetative",
        "notes": "Lower older leaves turning pale yellow from the tip inward.",
        "result": {
            "likely_issues": [{"name": "Nitrogen deficiency", "type": "nutrient", "confidence": "medium",
                               "evidence": "Pale yellow V-shaped area starting at the tip of lower, older leaves and moving along the midrib toward the base."}],
            "nutrient_note": "Side-dress nitrogen (urea) per your soil test or local recommendation; a foliar urea spray in the 1-2% range gives a quick but short-term response.",
            "what_to_check_in_field": ["Are the lower, older leaves affected first?", "Is it worse after heavy rain or waterlogging?", "When was the last urea top-dress?"],
            "treatment_guidance": "Confirm the pattern across the field, then correct with a nitrogen top-dress at the recommended rate. If using foliar urea, spray in the cool hours and stay within the recommended strength.",
            "see_expert": False,
        },
    },
    "Healthy leaf (baseline)": {
        "kind": "healthy",
        "result": {
            "likely_issues": [{"name": "No clear problem visible", "type": "unclear", "confidence": "medium",
                               "evidence": "Even deep-green colour, no spots, striping or feeding damage."}],
            "nutrient_note": "Colour looks adequate; no foliar feeding needed from this image alone.",
            "what_to_check_in_field": ["Look at several plants, not one leaf", "Check leaf undersides for eggs or insects"],
            "treatment_guidance": "No treatment indicated. Do not spray without a confirmed problem.",
            "see_expert": False,
        },
    },
    "Uniform yellowing (nitrogen-type)": {
        "kind": "nitrogen",
        "result": {
            "likely_issues": [{"name": "Nitrogen deficiency", "type": "nutrient", "confidence": "medium",
                               "evidence": "Pale yellow-green colour spreading evenly from the leaf tip towards the base."}],
            "nutrient_note": "A foliar urea spray in the 1-2% range is commonly used as a quick fix; also review the soil N top-dressing schedule.",
            "what_to_check_in_field": ["Is the yellowing on older (lower) leaves first?", "Is it patchy across the field (water-logging, soil) or uniform?", "When was the last urea application?"],
            "treatment_guidance": "Confirm with the field pattern and soil/leaf test, then correct with fertilizer. Spray in the early morning or late afternoon, outside the heat of the day.",
            "see_expert": False,
        },
    },
    "Brown spots with yellow halo (leaf spot)": {
        "kind": "spots",
        "result": {
            "likely_issues": [{"name": "Fungal or bacterial leaf spot / blight", "type": "disease", "confidence": "medium",
                               "evidence": "Round to irregular brown lesions surrounded by yellow halos scattered across the leaf."}],
            "nutrient_note": "Not primarily a nutrient problem.",
            "what_to_check_in_field": ["Does it spread in humid or wet weather?", "Are lesions on many plants or a few?", "Any water-soaked edges or powdery growth on the underside?"],
            "treatment_guidance": "Use a registered fungicide at the rate on its label, confirm the product with the local agriculture extension office, and avoid spraying in wind or just before rain.",
            "see_expert": True,
        },
    },
    "Pale stripes between veins (zinc-type)": {
        "kind": "zinc",
        "result": {
            "likely_issues": [{"name": "Zinc deficiency", "type": "nutrient", "confidence": "medium",
                               "evidence": "Pale interveinal bands with green veins, a common zinc deficiency pattern."}],
            "nutrient_note": "Foliar zinc sulphate at about 0.3-0.5% is a typical correction range; confirm with a soil test.",
            "what_to_check_in_field": ["Is it worse in alkaline or high-pH, calcareous soil patches?", "Do young leaves show the stripes first?", "Was zinc applied this season?"],
            "treatment_guidance": "Confirm the pattern across the field, then apply zinc at a recommended strength in cool hours. Do not exceed label or extension recommendations.",
            "see_expert": False,
        },
    },
    "Holes and ragged edges (chewing insects)": {
        "kind": "insect",
        "result": {
            "likely_issues": [{"name": "Chewing insect damage (caterpillars or beetles)", "type": "pest", "confidence": "medium",
                               "evidence": "Irregular holes and ragged margins with no disease-like discolouration."}],
            "nutrient_note": "Not a nutrient problem.",
            "what_to_check_in_field": ["Scout leaf undersides and the soil base, ideally at dusk or dawn", "Count insects per plant; compare with the economic threshold", "Look for frass (droppings) and egg clusters"],
            "treatment_guidance": "Only spray if scouting shows the pest count is above threshold. Use a registered product at the label rate, confirm with the extension office, and spray in calm, cool conditions.",
            "see_expert": True,
        },
    },
}


def make_sample_image(kind: str, size=(560, 400), seed: int = 7) -> bytes:
    """Draw a simple illustrative leaf for the given condition and return PNG bytes."""
    rnd = random.Random(seed + len(kind))
    W, H = size
    bg = Image.new("RGB", size, (92, 70, 48))
    bgd = ImageDraw.Draw(bg)
    for _ in range(900):  # soil speckle
        x, y = rnd.randrange(W), rnd.randrange(H)
        c = rnd.randint(-18, 18)
        bgd.point((x, y), fill=(92 + c, 70 + c, 48 + c))

    layer = Image.new("RGB", size, (60, 140, 50))
    mask = Image.new("L", size, 0)
    md, ld = ImageDraw.Draw(mask), ImageDraw.Draw(layer)

    # leaf outline: pointed lens shape along a horizontal axis
    x0, x1, cy, half = 60, W - 60, H // 2, 105
    top, bottom = [], []
    for i in range(61):
        t = i / 60
        w = half * (math.sin(math.pi * t) ** 0.85)
        top.append((x0 + (x1 - x0) * t, cy - w))
        bottom.append((x0 + (x1 - x0) * t, cy + w))
    outline = top + bottom[::-1]
    md.polygon(outline, fill=255)

    base = {"healthy": (50, 135, 50), "nitrogen": (165, 175, 60), "spots": (62, 140, 52),
            "zinc": (70, 145, 55), "insect": (64, 138, 52), "rust": (78, 150, 56),
            "curl": (40, 112, 44), "ricezinc": (112, 150, 62), "redrot": (88, 148, 58),
            "maizen": (70, 150, 55)}[kind]
    ld.polygon(outline, fill=base)

    if kind == "nitrogen":  # yellowing from the tip inwards
        for i in range(0, x1 - x0, 4):
            t = i / (x1 - x0)
            g = int(150 + 50 * t)
            ld.rectangle([x1 - i - 4, cy - half, x1 - i, cy + half], fill=(205 - int(30 * (1 - t)), g + 20, 55))
    if kind == "zinc":  # pale bands between veins
        for i in range(8):
            for sgn in (-1, 1):
                x = x0 + 40 + i * 52
                ld.polygon([(x, cy), (x + 22, cy + sgn * 8), (x + 36, cy + sgn * 95), (x + 8, cy + sgn * 95)],
                           fill=(210, 220, 120))
    if kind == "spots":
        for _ in range(26):
            x, y = rnd.randint(x0 + 30, x1 - 30), rnd.randint(cy - 70, cy + 70)
            r = rnd.randint(7, 16)
            ld.ellipse([x - r - 6, y - r - 6, x + r + 6, y + r + 6], fill=(205, 190, 70))
            ld.ellipse([x - r, y - r, x + r, y + r], fill=(105, 62, 30))

    if kind == "rust":  # rows of yellow-orange pustules parallel to the midrib
        for row in range(-4, 5):
            y = cy + row * 20
            x = x0 + 40
            while x < x1 - 50:
                seg = rnd.randint(10, 26)
                ld.rectangle([x, y - 2, x + seg, y + 2], fill=(226, 168, 34))
                x += seg + rnd.randint(6, 18)
    if kind == "ricezinc":  # rusty dusty specks, denser on the lower half
        for _ in range(160):
            x, y = rnd.randint(x0 + 20, x1 - 20), rnd.randint(cy - 85, cy + 85)
            if y > cy or rnd.random() < 0.4:
                r = rnd.randint(2, 5)
                ld.ellipse([x - r, y - r, x + r, y + r], fill=(150, 78, 36))
        ld.rectangle([x0, cy + 40, x1, cy + half], fill=(150, 160, 60))
        for _ in range(110):
            x, y = rnd.randint(x0 + 20, x1 - 20), rnd.randint(cy + 40, cy + 95)
            r = rnd.randint(2, 5)
            ld.ellipse([x - r, y - r, x + r, y + r], fill=(140, 70, 32))
    if kind == "redrot":  # red-brown streaks along the midrib with yellowing beyond
        ld.rectangle([x0, cy - 12, x1, cy + 12], fill=(170, 60, 42))
        for _ in range(14):
            x = rnd.randint(x0 + 30, x1 - 60)
            ld.ellipse([x, cy - 24, x + rnd.randint(30, 70), cy + 24], fill=(150, 45, 34))
        ld.rectangle([x1 - 140, cy - half, x1, cy + half], fill=(190, 190, 70))
    if kind == "maizen":  # yellow V from the tip along the midrib
        ld.polygon([(x1 + 5, cy), (x0 + 210, cy - half * 0.95), (x0 + 210, cy + half * 0.95)], fill=(214, 200, 66))
        ld.polygon([(x1 + 5, cy), (x0 + 250, cy - half * 0.5), (x0 + 250, cy + half * 0.5)], fill=(226, 212, 80))

    # midrib and side veins
    midrib = {"zinc": (40, 110, 40), "curl": (15, 60, 28), "redrot": (120, 40, 32), "maizen": (200, 210, 130)}
    vein_col = (15, 60, 28) if kind == "curl" else (45, 110, 45)
    ld.line([(x0 + 5, cy), (x1 - 5, cy)], fill=midrib.get(kind, (190, 205, 120)), width=8 if kind == "curl" else 5)
    for i in range(1, 9):
        x = x0 + i * (x1 - x0) / 9
        ld.line([(x, cy), (x + 60, cy - 85)], fill=vein_col, width=5 if kind == "curl" else 2)
        ld.line([(x, cy), (x + 60, cy + 85)], fill=vein_col, width=5 if kind == "curl" else 2)
    if kind == "curl":  # upward-curled margins look like dark thickened rims
        ld.line(outline + [outline[0]], fill=(14, 70, 30), width=12)

    if kind == "insect":  # bite holes and ragged margin
        for _ in range(11):
            x, y = rnd.randint(x0 + 50, x1 - 50), rnd.randint(cy - 60, cy + 60)
            r = rnd.randint(8, 22)
            md.ellipse([x - r, y - r, x + r, y + r], fill=0)
        for _ in range(9):
            x = rnd.randint(x0 + 60, x1 - 60)
            for sgn in (-1, 1):
                md.ellipse([x - 12, cy + sgn * half * 0.9 - 14, x + 12, cy + sgn * half * 0.9 + 14], fill=0)
        for _ in range(3):  # small dark insects
            x, y = rnd.randint(x0 + 80, x1 - 80), rnd.randint(cy - 40, cy + 40)
            ld.ellipse([x - 6, y - 4, x + 6, y + 4], fill=(30, 25, 20))

    mask = mask.filter(ImageFilter.GaussianBlur(1))
    layer, mask = layer.rotate(-14, resample=Image.BICUBIC), mask.rotate(-14, resample=Image.BICUBIC)
    bg.paste(layer, (0, 0), mask)
    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    return buf.getvalue()


def load_sample(meta: dict):
    """Return (image_bytes, media_type, is_real). Uses a real photo from ./samples/ if present."""
    f = meta.get("file")
    if f:
        p = Path(__file__).resolve().parent / f
        if p.is_file():
            ext = p.suffix.lower()
            mt = {".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
            return p.read_bytes(), mt, True
    return make_sample_image(meta["kind"]), "image/png", False


def render_result(res: dict):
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

tab1, tab_demo, tab2, tab3 = st.tabs(["📷 Photo advisor", "🧪 Sample demo", "🌬️ Spray window", "🧮 Tank-mix calculator"])

# ---- Tab 1
with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        up = st.file_uploader("Upload a clear photo of the affected leaf/plant", type=["jpg", "jpeg", "png", "webp"])
        notes = st.text_area("Anything else? (spots, insects seen, when it started, recent sprays)")
        if up:
            st.image(up, width="stretch")
    with c2:
        if up and st.button("Analyse photo", type="primary"):
            if not api_key:
                st.warning("Enter an API key in the sidebar to analyse the photo, or use the symptom table below.")
            else:
                try:
                    with st.spinner("Analysing..."):
                        res = diagnose(up.getvalue(), up.type, crop, stage, notes, api_key)
                    render_result(res)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not analyse the photo: {e}")
        st.caption("Photo diagnosis can be wrong. Treat results as a prompt to inspect the field, not a prescription.")
    st.subheader("Foliar nutrient reference (typical ranges)")
    st.dataframe(FOLIAR_GUIDE, hide_index=True, width="stretch")
    st.caption("For pesticides, always use a registered product at the label rate.")

# ---- Sample demo tab
with tab_demo:
    st.markdown("Try the Photo advisor without uploading anything. Pick a built-in sample, then view the example advice.")
    st.caption("Each sample uses a real photo if you place one in a `samples/` folder next to app.py "
               "(e.g. samples/wheat_rust.jpg); otherwise the app draws a simple illustration. Example advice is pre-written; "
               "add an API key in the sidebar to run a live analysis on the same image.")
    d1, d2 = st.columns([1, 1])
    with d1:
        choice = st.selectbox("Sample image", list(SAMPLES.keys()))
        sample = SAMPLES[choice]
        img_bytes, img_type, is_real = load_sample(sample)
        st.image(img_bytes, caption=choice + ("" if is_real else " (illustration, not a real photo)"), width="stretch")
        demo_crop = sample.get("crop", crop)
        demo_stage = sample.get("stage", stage)
        demo_notes = st.text_area("Field notes (pre-filled for this sample)", value=sample.get("notes", ""), key=f"demo_notes_{choice}")
        st.caption(f"Crop: **{demo_crop}** | Stage: **{demo_stage}**")
    with d2:
        show_example = st.button("Show example advice", type="primary", key="demo_example")
        run_live = st.button("Analyse live with API key", key="demo_live")
        if show_example:
            st.info("Pre-written example output for this sample.")
            render_result(sample["result"])
        if run_live:
            if not api_key:
                st.warning("Enter an API key in the sidebar to run a live analysis.")
            else:
                try:
                    with st.spinner("Analysing..."):
                        note = demo_notes + ("" if is_real else " (This image is a drawn illustration, not a real photo.)")
                        res = diagnose(img_bytes, img_type, demo_crop, demo_stage, note, api_key)
                    render_result(res)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not analyse the sample: {e}")
    st.caption("Photo diagnosis can be wrong. Treat results as a prompt to inspect the field, not a prescription.")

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
            hide_index=True, width="stretch",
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
