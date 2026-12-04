def occasion_matches(item: dict, req_occ: str, custom_purpose: str) -> bool:
    o_req = (req_occ or "").strip().lower()
    if o_req in ("", "all", "all occasions"):
        return True

    ai_meta = item.get("ai_tags", {})
    inferred = [o.strip().lower() for o in ai_meta.get("inferred_occasions", [])]
    top_level_occs = [o.strip().lower() for o in item.get("occasions", [])]
    primary_occ = (item.get("occasion") or "").strip().lower()
    purpose_tokens = set(re.findall(r"[a-z]+", (custom_purpose or "").lower()))

    all_occs = set(inferred + top_level_occs + ([primary_occ] if primary_occ else []))

    if o_req in all_occs:
        return True

    if o_req in purpose_tokens:
        return True

    return False


@app.post("/api/upload-clothing")
async def upload_clothing(
    user_id: str = Form(...),
    season: str = Form(...),
    occasion: str = Form("Casual"),
    occasions: str = Form(""),
    file: UploadFile = File(...),
):
    if wardrobe_collection is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    raw_multi = [o.strip().title() for o in occasions.split(",") if o.strip()]
    # Deduplicate while preserving order
    selected_occasions = list(dict.fromkeys(raw_multi))

    dropdown_occ = occasion.strip().title() or "Casual"
    if selected_occasions:
        final_occasions = selected_occasions
        primary_occ = selected_occasions[0]
    else:
        final_occasions = [dropdown_occ]
        primary_occ = dropdown_occ

    try:
        ai_tags, image_data_uri = analyze_clothing_image(
            raw_bytes, season, primary_occ, file.filename or "item.jpg"
        )
        ai_tags["inferred_occasions"] = final_occasions
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")

    doc = {
        "user_id": user_id.strip(),
        "filename": file.filename,
        "season": season.strip(),
        "occasion": primary_occ,
        "occasions": final_occasions,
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
    cursor = wardrobe_collection.find(query).sort("created_at", -1)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        # Ensure occasions list is always populated on returned items
        ai_occs = doc.get("ai_tags", {}).get("inferred_occasions") or []
        top_occs = doc.get("occasions") or []
        merged = list(dict.fromkeys([o for o in (top_occs + ai_occs) if o]))
        if not merged and doc.get("occasion"):
            merged = [doc["occasion"]]
        doc["occasions"] = merged
        if "ai_tags" in doc and isinstance(doc["ai_tags"], dict):
            doc["ai_tags"]["inferred_occasions"] = merged

        filename_lower = (doc.get("filename") or "").lower()
        if season and not season_matches(doc.get("season", ""), season, filename_lower):
            continue
        if occasion and not occasion_matches(doc, occasion, ""):
            continue
        items.append(doc)

    return {"user_id": user_id, "count": len(items), "items": items}
