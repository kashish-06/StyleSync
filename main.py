import base64
import io
import os
import re
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from bson import ObjectId
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from PIL import Image
from pydantic import BaseModel
from sklearn.cluster import KMeans

MONGO_URI = os.getenv("MONGO_URI", "")
DB_NAME = os.getenv("MONGO_DB_NAME", "stylesync_db")

app = FastAPI(title="StyleSync AI/ML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client: Optional[AsyncIOMotorClient] = None
db = None
wardrobe_collection = None


@app.on_event("startup")
async def startup_db_client():
    global client, db, wardrobe_collection
    if not MONGO_URI:
        raise RuntimeError("MONGO_URI environment variable is not set.")
    client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=10000)
    db = client[DB_NAME]
    wardrobe_collection = db["wardrobe_items"]


@app.on_event("shutdown")
async def shutdown_db_client():
    global client
    if client:
        client.close()


class OutfitRequest(BaseModel):
    user_id: str
    season: str
    occasion: str
    custom_purpose: str = ""


def rgb_to_color_name(r: int, g: int, b: int) -> str:
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    diff = max_c - min_c

    if max_c < 45:
        return "Black"
    if min_c > 210 and diff < 25:
        return "White"
    if diff < 22:
        return "Grey" if max_c < 165 else "Off-White / Cream"
    if r > 170 and g > 140 and b < 90:
        return "Gold / Mustard"
    if r > 180 and g < 90 and b < 90:
        return "Red"
    if r > 190 and 90 <= g <= 165 and b < 90:
        return "Orange / Rust"
    if r > 185 and g > 175 and b < 100:
        return "Yellow"
    if g > 130 and g >= r and g >= b:
        return "Green"
    if b > 145 and b >= r and b >= g - 15:
        return "Blue" if r < 120 else "Indigo / Lavender"
    if r > 175 and b > 130 and g < 140:
        return "Pink / Magenta"
    if r > 110 and 60 <= g <= 135 and b < 80:
        return "Brown"
    return "Multi-Tone"


def create_thumbnail_data_uri(img: Image.Image) -> str:
    preview = img.copy()
    preview.thumbnail((500, 500))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def analyze_clothing_image(
    image_bytes: bytes, season: str, occasion: str, filename: str
) -> tuple[dict, str]:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_data_uri = create_thumbnail_data_uri(img)

    img_small = img.resize((120, 120))
    pixels = np.asarray(img_small, dtype=np.float32).reshape(-1, 3)

    n_clusters = min(4, len(pixels))
    kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_

    counts = np.bincount(labels, minlength=n_clusters)
    sorted_indices = np.argsort(-counts)

    palette_hex = []
    color_names = []
    for idx in sorted_indices:
        cr, cg, cb = [int(np.clip(round(v), 0, 255)) for v in centers[idx]]
        hex_code = f"#{cr:02x}{cg:02x}{cb:02x}"
        palette_hex.append(hex_code)
        cname = rgb_to_color_name(cr, cg, cb)
        if cname not in color_names:
            color_names.append(cname)

    mean_rgb = pixels.mean(axis=0)
    brightness = float(np.mean(mean_rgb) / 255.0)
    warmth_score = float((mean_rgb[0] + 0.5 * mean_rgb[1] - mean_rgb[2]) / 255.0)

    if warmth_score > 0.22:
        tone = "Warm"
    elif warmth_score < -0.05:
        tone = "Cool"
    else:
        tone = "Neutral"

    lower_name = filename.lower()
    chosen_occ = occasion.strip().title() if occasion.strip() else "Casual"

    is_wedding_hint = any(
        k in lower_name for k in ["wed", "wedding", "bridal", "lehenga", "sherwani", "gown"]
    )
    is_party_hint = any(
        k in lower_name for k in ["party", "club", "cocktail", "festive", "ethnic"]
    )

    if chosen_occ == "Wedding" or is_wedding_hint:
        garment_type = "Wedding / Bridal Wear"
        occasions = ["Wedding"]
    elif chosen_occ == "Party" or is_party_hint:
        garment_type = "Party / Occasion Wear"
        occasions = ["Party"]
    elif chosen_occ == "Office" or any(k in lower_name for k in ["blazer", "suit", "formal", "office"]):
        garment_type = "Formal / Office Wear"
        occasions = ["Office"]
    elif chosen_occ == "College" or any(k in lower_name for k in ["col_", "college", "campus"]):
        garment_type = "College Wear"
        occasions = ["College"]
    else:
        garment_type = "Casual Outfit"
        occasions = ["Casual"]

    tags = {
        "garment_type": garment_type,
        "dominant_colors": color_names[:3],
        "palette_hex": palette_hex[:3],
        "color_tone": tone,
        "brightness": round(brightness, 2),
        "inferred_occasions": occasions,
        "season": season,
    }
    return tags, image_data_uri


def season_matches(item_season: str, req_season: str, filename_lower: str) -> bool:
    s_req = (req_season or "").strip().lower()
    if s_req in ("", "all", "all seasons"):
        return True

    s_item = (item_season or "").strip().lower()
    if "all seasons" in s_item:
        return True

    if "winter" in s_req:
        if "summer" in s_item and "winter" not in s_item:
            return False
        if "summer" in filename_lower and "winter" not in filename_lower:
            return False
        return "winter" in s_item or "winter" in filename_lower

    if "summer" in s_req:
        if "winter" in s_item and "summer" not in s_item:
            return False
        if ("winter" in filename_lower or "coat" in filename_lower or "sweater" in filename_lower) and "summer" not in filename_lower:
            return False
        return "summer" in s_item or "summer" in filename_lower

    return s_req in s_item or s_item in s_req


def occasion_matches(item: dict, req_occ: str, custom_purpose: str) -> bool:
    o_req = (req_occ or "").strip().lower()
    if o_req in ("", "all", "all occasions"):
        return True

    ai_meta = item.get("ai_tags", {})
    occasions = [o.strip().lower() for o in ai_meta.get("inferred_occasions", [])]
    primary_occ = (item.get("occasion") or "").strip().lower()
    purpose_tokens = set(re.findall(r"[a-z]+", (custom_purpose or "").lower()))

    if primary_occ == o_req or o_req in occasions:
        return True

    if o_req in purpose_tokens:
        return True

    return False


def score_item_for_context(
    item: dict, season: str, occasion_tag: str, custom_purpose: str
) -> tuple[float, list[str], bool]:
    reasons = []
    filename_lower = (item.get("filename") or "").lower()
    item_season = (item.get("season") or "").strip()

    s_ok = season_matches(item_season, season, filename_lower)
    o_ok = occasion_matches(item, occasion_tag, custom_purpose)

    score = 0.0
    if s_ok:
        score += 4.0
        reasons.append(f"matches {season}")
    else:
        score -= 10.0
        reasons.append(f"not {season}")

    if o_ok:
        score += 5.0
        reasons.append(f"matches {occasion_tag}")
    else:
        score -= 10.0
        reasons.append(f"not {occasion_tag}")

    exact_match = s_ok and o_ok
    return round(score, 2), reasons, exact_match


@app.get("/")
async def root():
    return {"status": "ok", "service": "StyleSync AI/ML Backend", "version": "2.4-multi-occasion"}


@app.post("/api/upload-clothing")
async def upload_clothing(
