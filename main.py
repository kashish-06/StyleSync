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
    """Map an RGB triplet to a readable color name."""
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


def analyze_clothing_image(image_bytes: bytes, season: str, filename: str) -> dict:
    """Extract AI/ML visual features: dominant colors via KMeans, tone, brightness, and inferred occasions."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_small = img.resize((120, 120))
    pixels = np.asarray(img_small, dtype=np.float32).reshape(-1, 3)

    # Use KMeans clustering to find top color clusters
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
    brightness = float(np.mean(mean_rgb) / 255.0)  # 0.0 (dark) to 1.0 (bright)

    # Warmth score based on red/yellow vs blue balance
    warmth_score = float((mean_rgb[0] + 0.5 * mean_rgb[1] - mean_rgb[2]) / 255.0)
    if warmth_score > 0.22:
        tone = "Warm"
    elif warmth_score < -0.05:
        tone = "Cool"
    else:
        tone = "Neutral"

    # Infer garment type and occasions from filename + visual features
    lower_name = filename.lower()
    if any(k in lower_name for k in ["kurti", "kurta", "saree", "lehenga", "ethnic", "anarkali", "sherwani"]):
        garment_type = "Ethnic Wear"
    elif any(k in lower_name for k in ["blazer", "suit", "shirt", "formal", "trouser", "blouse"]):
        garment_type = "Formal / Smart Wear"
    elif any(k in lower_name for k in ["hoodie", "jacket", "sweater", "coat", "cardigan"]):
        garment_type = "Outerwear / Layer"
    elif any(k in lower_name for k in ["dress", "gown", "frock", "skirt"]):
        garment_type = "Dress"
    else:
        garment_type = "Casual Top / Outfit"

    inferred_occasions = ["Casual", "College"]
    if garment_type == "Ethnic Wear" or any(c in color_names for c in ["Red", "Gold / Mustard", "Pink / Magenta"]):
        inferred_occasions.extend(["Wedding", "Party"])
    if garment_type == "Formal / Smart Wear" or tone == "Neutral":
        inferred_occasions.append("Office")
    if brightness > 0.65 or any(c in color_names for c in ["Red", "Pink / Magenta", "Yellow"]):
        if "Party" not in inferred_occasions:
            inferred_occasions.append("Party")

    return {
        "garment_type": garment_type,
        "dominant_colors": color_names[:3],
        "palette_hex": palette_hex[:3],
        "color_tone": tone,
        "brightness": round(brightness, 2),
        "inferred_occasions": inferred_occasions,
        "season": season,
    }


def score_item_for_context(item: dict, season: str, occasion_text: str) -> tuple[float, list[str]]:
    """ML/heuristic scoring model ranking how well a wardrobe item matches season & purpose."""
    score = 0.0
    reasons = []

    item_season = (item.get("season") or "").lower()
    req_season = season.lower()
    if req_season in ("all", "all seasons", "") or req_season in item_season or item_season in req_season:
        score += 3.0
        reasons.append(f"matches {season}")
    else:
        score -= 1.0

    ai_meta = item.get("ai_tags", {})
    occasions = [o.lower() for o in ai_meta.get("inferred_occasions", [])]
    tone = ai_meta.get("color_tone", "Neutral")

    purpose_clean = occasion_text.lower().strip()
    tokens = re.findall(r"[a-z]+", purpose_clean)

    occasion_matched = False
    for tok in tokens:
        if tok in occasions:
            score += 3.5
            occasion_matched = True
            reasons.append(f"fits {tok}")
        if tok in ("office", "interview", "formal", "seminar", "work") and tone == "Neutral":
            score += 1.5
            reasons.append("clean neutral tone for work/formal setting")
        if tok in ("wedding", "party", "festive", "celebration", "night") and tone in ("Warm", "Cool"):
            score += 1.5
            reasons.append(f"{tone.lower()} palette stands out for events")
        if tok in ("college", "casual", "daily", "outing", "travel") and ai_meta.get("garment_type") in ("Casual Top / Outfit", "Dress", "Ethnic Wear"):
            score += 1.2
            reasons.append("comfortable everyday silhouette")

    if not occasion_matched and purpose_clean:
        score += 0.5

    # Slight boost for items with rich detected colors
    colors = ai_meta.get("dominant_colors", [])
    if colors:
        score += 0.5

    return round(score, 2), reasons


@app.get("/")
async def root():
    return {"status": "ok", "service": "StyleSync AI/ML Backend"}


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
        ai_tags = analyze_clothing_image(raw_bytes, season, file.filename or "item.jpg")
        # Include user-selected occasion at the front of inferred_occasions
        existing_occ = ai_tags.get("inferred_occasions", [])
        merged_occ = [occasion] + [o for o in existing_occ if o.lower() != occasion.lower()]
        ai_tags["inferred_occasions"] = merged_occ
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")

    doc = {
        "user_id": user_id.strip(),
        "filename": file.filename,
        "season": season.strip(),
        "occasion": occasion.strip(),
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
            occ_list = [o.lower() for o in doc.get("ai_tags", {}).get("inferred_occasions", [])]
            if occasion.lower() not in occ_list and occasion.lower() != (doc.get("occasion") or "").lower():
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

    combined_purpose = f"{req.occasion} {req.custom_purpose}".strip()
    scored = []
    for item in all_items:
        pts, reasons = score_item_for_context(item, req.season, combined_purpose)
        scored.append((pts, reasons, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_picks = scored[: min(3, len(scored))]

    selected_summary = []
    for pts, reasons, item in top_picks:
        ai_meta = item.get("ai_tags", {})
        colors_str = ", ".join(ai_meta.get("dominant_colors", [])) or "Assorted"
        g_type = ai_meta.get("garment_type", "Outfit")
        reason_str = "; ".join(dict.fromkeys(reasons)) if reasons else "versatile wardrobe piece"
        selected_summary.append({
            "id": item["_id"],
            "filename": item.get("filename"),
            "garment_type": g_type,
            "colors": colors_str,
            "tone": ai_meta.get("color_tone", "Neutral"),
            "score": pts,
            "why": reason_str,
        })

    purpose_label = f"{req.occasion}" + (f" — \"{req.custom_purpose.strip()}\"" if req.custom_purpose.strip() else "")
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
