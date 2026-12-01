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
    is_party_hint = any(k in lower_name for k in ["party", "club", "cocktail", "festive", "ethnic"])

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
        occasions = ["College", "Casual"]
    else:
        garment_type = "Casual Outfit"
        occasions = ["Casual", "College"]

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


def score_item_for_context(
    item: dict, season: str, occasion_tag: str, custom_purpose: str
) -> tuple[float, list[str]]:
    score = 0.0
    reasons = []

    item_season = (item.get("season") or "").lower()
    req_season = season.lower()
    if req_season in ("all", "all seasons", "") or req_season in item_season or item_season in req_season:
        score += 3.0
        reasons.append(f"matches {season}")
    else:
        score -= 2.5

    ai_meta = item.get("ai_tags", {})
    garment_type = ai_meta.get("garment_type", "Outfit")
    occasions = [o.lower() for o in ai_meta.get("inferred_occasions", [])]
    item_primary_occ = (item.get("occasion") or "").lower()
    filename_lower = (item.get("filename") or "").lower()

    req_occ = occasion_tag.lower().strip()
    purpose_clean = f"{req_occ} {custom_purpose}".lower().strip()
    tokens = set(re.findall(r"[a-z]+", purpose_clean))

    is_wedding_item = (
        garment_type == "Wedding / Bridal Wear"
        or item_primary_occ == "wedding"
        or any(k in filename_lower for k in ["wed", "wedding", "bridal", "lehenga"])
    )

    if req_occ and (req_occ in occasions or req_occ == item_primary_occ):
        score += 5.0
        reasons.append(f"matches {occasion_tag}")
    else:
        score -= 4.0

    # Keep wedding wear out of casual/college/office/party unless requested
    if is_wedding_item and req_occ != "wedding":
        score -= 8.0
        reasons.append("wedding wear kept for wedding occasions")

    # Keep casual/college items down when party or wedding is selected unless matched
    if req_occ in ("party", "wedding") and req_occ not in occasions and item_primary_occ != req_occ:
        score -= 5.0

    if any(tok in occasions for tok in tokens) and req_occ not in occasions:
        score += 1.5
        reasons.append("matches purpose notes")

    return round(score, 2), reasons


@app.get("/")
async def root():
    return {"status": "ok", "service": "StyleSync AI/ML Backend", "version": "2.1-clean"}


@app.post("/api/upload-clothing")
async def upload_clothing(
    user_id: str = Form(...),
    season: str = Form(...),
    occasion: str = Form("Casual"),
    file: UploadFile = File(...),
):
    if wardrobe_collection is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        ai_tags, image_data_uri = analyze_clothing_image(
            raw_bytes, season, occasion, file.filename or "item.jpg"
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")

    doc = {
        "user_id": user_id.strip(),
        "filename": file.filename,
        "season": season.strip(),
        "occasion": occasion.strip(),
        "image_url": image_data_uri,
        "ai_tags": ai_tags,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    result = await wardrobe_collection.insert_one(doc)
    doc["_id"] = str(result.inserted_id)

    return {"message": "Clothing uploaded and analyzed with AI/ML.", "item": doc}


@app.get("/api/wardrobe/{user_id}")
async def get_wardrobe(user_id: str, season: Optional[str] = None, occasion: Optional[str] = None):
    if wardrobe_collection is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    query = {"user_id": user_id.strip()}
    if season and season.lower() not in ("all", "all seasons", ""):
        query["season"] = {"$regex": f"^{season.strip()}$", "$options": "i"}

    cursor = wardrobe_collection.find(query).sort("created_at", -1)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        if occasion and occasion.lower() not in ("all", "all occasions", ""):
            req_o = occasion.strip().lower()
            occ_list = [o.lower() for o in doc.get("ai_tags", {}).get("inferred_occasions", [])]
            primary_o = (doc.get("occasion") or "").strip().lower()
            if req_o not in occ_list and req_o != primary_o:
                continue
        items.append(doc)

    return {"user_id": user_id, "count": len(items), "items": items}


@app.delete("/api/clothing/{item_id}")
async def delete_clothing(item_id: str):
    if wardrobe_collection is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")
    if not ObjectId.is_valid(item_id):
        raise HTTPException(status_code=400, detail="Invalid item ID.")

    deleted = await wardrobe_collection.delete_one({"_id": ObjectId(item_id)})
    if deleted.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Item not found.")

    return {"message": "Clothing item removed from wardrobe.", "id": item_id}


@app.post("/api/recommend-outfit")
async def recommend_outfit(req: OutfitRequest):
    if wardrobe_collection is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    cursor = wardrobe_collection.find({"user_id": req.user_id.strip()})
    all_items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        all_items.append(doc)

    if not all_items:
        return {
            "recommendation": "Your digital wardrobe is currently empty. Upload clothing items first to get AI/ML outfit suggestions.",
            "selected_items": [],
        }

    scored = []
    for item in all_items:
        pts, reasons = score_item_for_context(item, req.season, req.occasion, req.custom_purpose)
        scored.append((pts, reasons, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    matching_items = [entry for entry in scored if entry[0] > 0]
    if not matching_items:
        return {
            "recommendation": f"No matching items found in your wardrobe for {req.season} ({req.occasion}). Upload an item tagged for {req.occasion} or try another season/occasion.",
            "selected_items": [],
        }

    top_picks = matching_items[: min(3, len(matching_items))]

    selected_summary = []
    for pts, reasons, item in top_picks:
        ai_meta = item.get("ai_tags", {})
        colors_str = ", ".join(ai_meta.get("dominant_colors", [])) or "Assorted"
        g_type = ai_meta.get("garment_type", "Outfit")
        reason_str = "; ".join(dict.fromkeys(reasons)) if reasons else "versatile wardrobe piece"
        selected_summary.append({
            "id": item["_id"],
            "filename": item.get("filename"),
            "image_url": item.get("image_url", ""),
            "garment_type": g_type,
            "colors": colors_str,
            "tone": ai_meta.get("color_tone", "Neutral"),
            "score": pts,
            "why": reason_str,
        })

    purpose_label = f"{req.occasion}" + (
        f" — \"{req.custom_purpose.strip()}\"" if req.custom_purpose.strip() else ""
    )
    lines = [
        f"AI/ML Outfit Plan for {req.season} ({purpose_label}):",
        "",
    ]
    for idx, entry in enumerate(selected_summary, start=1):
        lines.append(
            f"{idx}. {entry['filename']} ({entry['garment_type']} · {entry['colors']} · {entry['tone']} tone) — Score {entry['score']}: {entry['why']}."
        )

    lines.append("")
    lines.append(
        "Styling Tip: Pair bold or patterned pieces with neutral accessories and footwear suitable for the venue and weather."
    )

    return {
        "recommendation": "\n".join(lines),
        "selected_items": selected_summary,
    }
