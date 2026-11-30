import os
import certifi
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from motor.motor_asyncio import AsyncIOMotorClient
from PIL import Image
from dotenv import load_dotenv
from bson import ObjectId

load_dotenv()

app = FastAPI(title="StyleSync API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Mount the uploads directory so image URLs can be accessed by the frontend
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# MongoDB Atlas Cloud Connection URI
MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://kashishgoswami262827_db_user:KwxaGyfrflt4io4a@cluster0.8sggdg2.mongodb.net/?retryWrites=true&w=majority"
)

client = AsyncIOMotorClient(MONGO_URI, tlsCAFile=certifi.where())
db = client.stylesync_db

@app.get("/")
async def root():
    return {"message": "Welcome to StyleSync API! Your Smart Wardrobe AI is active."}

@app.post("/api/upload-clothing")
async def upload_clothing(
    user_id: str = Form(...),
    season: str = Form("All Season"),  # Captures the season selected from the frontend dropdown
    file: UploadFile = File(...)
):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Open image with Pillow and analyze dominant color / proportions
        image = Image.open(file_path).convert("RGB")
        width, height = image.size
        
        # Simple AI heuristic color & category analysis based on image dimensions and pixel samples
        r, g, b = image.resize((1, 1)).getpixel((0, 0))
        
        # Determine dominant color name
        if r > 150 and g < 100 and b < 100:
            color = "Red"
        elif b > 150 and r < 100:
            color = "Blue"
        elif g > 150 and r < 100:
            color = "Green"
        elif r > 200 and g > 200 and b > 200:
            color = "White"
        elif r < 50 and g < 50 and b < 50:
            color = "Black"
        else:
            color = "Neutral / Assorted"

        # Determine category based on aspect ratio
        aspect_ratio = height / width
        if aspect_ratio > 1.2:
            category = "Dress / Full Body"
        elif aspect_ratio < 0.8:
            category = "Bottoms / Pants"
        else:
            category = "Top / T-Shirt"

        ai_tags = {
            "category": category,
            "color": color,
            "season": season,  # Saves the user's selected season tag into MongoDB
            "formality": "Casual"
        }

        item_data = {
            "user_id": user_id,
            "image_path": file_path,
            "tags": ai_tags
        }
        
        # Save item metadata to MongoDB Atlas Cloud Database
        result = await db.clothing_items.insert_one(item_data)
        
        return {
            "success": True,
            "message": "Clothing uploaded, analyzed by Smart Vision AI, and saved to MongoDB Atlas!",
            "item_id": str(result.inserted_id),
            "ai_tags": ai_tags
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/wardrobe/{user_id}")
async def get_wardrobe(user_id: str):
    items = []
    cursor = db.clothing_items.find({"user_id": user_id})
    async for document in cursor:
        document["_id"] = str(document["_id"])
        items.append(document)
    return {"user_id": user_id, "wardrobe": items}

# Endpoint to get smart outfit recommendations
@app.get("/api/recommend/{user_id}")
async def recommend_outfit(user_id: str):
    # Fetch all items for the user from MongoDB Atlas
    items = []
    cursor = db.clothing_items.find({"user_id": user_id})
    async for document in cursor:
        items.append(document)
    
    if not items:
        return {
            "success": False,
            "message": "No clothing items found in your wardrobe! Please upload some items first."
        }
    
    # Simple recommendation engine logic
    tops = [item for item in items if "Top" in item["tags"].get("category", "") or "Dress" in item["tags"].get("category", "")]
    bottoms = [item for item in items if "Bottom" in item["tags"].get("category", "")]
    
    # Select recommendations or fallback to general items
    recommended_top = tops[0] if tops else items[0]
    recommended_bottom = bottoms[0] if bottoms else (items[1] if len(items) > 1 else items[0])
    
    return {
        "success": True,
        "message": "Outfit recommendation generated successfully!",
        "outfit": {
            "top_or_main": {
                "id": str(recommended_top["_id"]),
                "category": recommended_top["tags"].get("category"),
                "color": recommended_top["tags"].get("color"),
                "image": recommended_top["image_path"]
            },
            "bottom_or_pairing": {
                "id": str(recommended_bottom["_id"]),
                "category": recommended_bottom["tags"].get("category"),
                "color": recommended_bottom["tags"].get("color"),
                "image": recommended_bottom["image_path"]
            },
            "style_tip": "Great match for a casual day out! Balanced with complementary colors."
        }
    }

# Delete a clothing item by ID
@app.delete("/api/clothing/{item_id}")
async def delete_clothing(item_id: str):
    try:
        # Find the item first to get its image file path
        item = await db.clothing_items.find_one({"_id": ObjectId(item_id)})
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        
        # Delete the document from MongoDB Atlas
        await db.clothing_items.delete_one({"_id": ObjectId(item_id)})
        
        # Delete the local image file to keep storage clean
        if os.path.exists(item["image_path"]):
            os.remove(item["image_path"])
            
        return {
            "success": True,
            "message": "Clothing item deleted successfully!"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))