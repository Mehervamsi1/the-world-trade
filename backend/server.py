from fastapi import FastAPI, APIRouter, HTTPException, Depends, Header
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import uuid
import hashlib
import hmac
import json
import httpx
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime, timezone, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

JWT_SECRET = os.environ.get('JWT_SECRET', 'fallback-secret')
WORLD_NEWS_API_KEY = os.environ.get('WORLD_NEWS_API_KEY', '')
ALPHA_VANTAGE_KEY = os.environ.get('ALPHA_VANTAGE_KEY', '')

app = FastAPI()
api_router = APIRouter(prefix="/api")
sentiment_analyzer = SentimentIntensityAnalyzer()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ─── Utility ───
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def create_token(user_id: str, email: str) -> str:
    import base64, json, time
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256"}).encode()).decode()
    payload_data = {"user_id": user_id, "email": email, "exp": int(time.time()) + 86400 * 7}
    payload = base64.urlsafe_b64encode(json.dumps(payload_data).encode()).decode()
    signature = hmac.new(JWT_SECRET.encode(), f"{header}.{payload}".encode(), hashlib.sha256).hexdigest()
    return f"{header}.{payload}.{signature}"

def verify_token(token: str) -> dict:
    import base64, json, time
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header, payload, signature = parts
        expected_sig = hmac.new(JWT_SECRET.encode(), f"{header}.{payload}".encode(), hashlib.sha256).hexdigest()
        if signature != expected_sig:
            return None
        payload_data = json.loads(base64.urlsafe_b64decode(payload + "=="))
        if payload_data.get("exp", 0) < time.time():
            return None
        return payload_data
    except Exception:
        return None

async def get_current_user(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = authorization.split(" ")[1]
    user_data = verify_token(token)
    if not user_data:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user_data

# ─── Models ───
class RegisterInput(BaseModel):
    email: str
    password: str
    name: str = "Analyst"

class LoginInput(BaseModel):
    email: str
    password: str

class WatchlistInput(BaseModel):
    name: str
    route_from: str
    route_to: str
    commodity: str = "General"

class StrikeInput(BaseModel):
    country_code: str
    timeline: str = "1month"
    commodity_filter: Optional[str] = None

# ─── Auth ───
@api_router.post("/auth/register")
async def register(input: RegisterInput):
    existing = await db.users.find_one({"email": input.email}, {"_id": 0})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    user_id = str(uuid.uuid4())
    user_doc = {
        "id": user_id, "email": input.email, "name": input.name,
        "password_hash": hash_password(input.password),
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    await db.users.insert_one(user_doc)
    token = create_token(user_id, input.email)
    return {"token": token, "user": {"id": user_id, "email": input.email, "name": input.name}}

@api_router.post("/auth/login")
async def login(input: LoginInput):
    user = await db.users.find_one({"email": input.email}, {"_id": 0})
    if not user or user["password_hash"] != hash_password(input.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token(user["id"], user["email"])
    return {"token": token, "user": {"id": user["id"], "email": user["email"], "name": user["name"]}}

@api_router.get("/auth/me")
async def get_me(user=Depends(get_current_user)):
    u = await db.users.find_one({"id": user["user_id"]}, {"_id": 0, "password_hash": 0})
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    return u

# ─── Country Data ───
COUNTRIES_DATA = {
    "US": {"name": "United States", "code": "US", "lat": 38.9, "lng": -77.0, "gdp": 25460, "region": "North America",
           "exports": {"total": 2085, "top": ["Refined Petroleum", "Crude Petroleum", "Integrated Circuits", "Aircraft", "Soybeans"]},
           "imports": {"total": 3277, "top": ["Cars", "Crude Petroleum", "Computers", "Packaged Medicaments", "Broadcasting Equipment"]},
           "trade_partners": ["CN", "CA", "MX", "JP", "DE", "KR", "GB", "IN", "TW", "BR"],
           "commodities": {"oil": 0.05, "energy": 0.10, "semiconductors": 0.25, "grain": 0.20, "metals": 0.05, "vehicles": 0.12, "pharma": 0.08, "tech": 0.15}},
    "CN": {"name": "China", "code": "CN", "lat": 39.9, "lng": 116.4, "gdp": 17960, "region": "East Asia",
           "exports": {"total": 3594, "top": ["Broadcasting Equipment", "Computers", "Integrated Circuits", "Office Machine Parts", "Telephones"]},
           "imports": {"total": 2716, "top": ["Crude Petroleum", "Integrated Circuits", "Iron Ore", "Gold", "Soybeans"]},
           "trade_partners": ["US", "JP", "KR", "DE", "AU", "TW", "BR", "SG", "MY", "RU"],
           "commodities": {"oil": 0.08, "energy": 0.12, "semiconductors": 0.35, "grain": 0.05, "metals": 0.15, "vehicles": 0.08, "pharma": 0.04, "tech": 0.13}},
    "DE": {"name": "Germany", "code": "DE", "lat": 52.5, "lng": 13.4, "gdp": 4260, "region": "Europe",
           "exports": {"total": 1810, "top": ["Cars", "Vehicle Parts", "Packaged Medicaments", "Aircraft", "Computers"]},
           "imports": {"total": 1445, "top": ["Crude Petroleum", "Cars", "Vehicle Parts", "Refined Petroleum", "Computers"]},
           "trade_partners": ["US", "CN", "FR", "NL", "PL", "IT", "AT", "GB", "CZ", "CH"],
           "commodities": {"oil": 0.05, "energy": 0.10, "semiconductors": 0.15, "grain": 0.08, "metals": 0.12, "vehicles": 0.25, "pharma": 0.10, "tech": 0.15}},
    "JP": {"name": "Japan", "code": "JP", "lat": 35.7, "lng": 139.7, "gdp": 4230, "region": "East Asia",
           "exports": {"total": 756, "top": ["Cars", "Integrated Circuits", "Vehicle Parts", "Machinery", "Iron/Steel"]},
           "imports": {"total": 897, "top": ["Crude Petroleum", "LNG", "Computers", "Refined Petroleum", "Coal"]},
           "trade_partners": ["CN", "US", "KR", "TW", "AU", "TH", "DE", "SG", "MY", "ID"],
           "commodities": {"oil": 0.12, "energy": 0.18, "semiconductors": 0.30, "grain": 0.03, "metals": 0.10, "vehicles": 0.15, "pharma": 0.04, "tech": 0.08}},
    "GB": {"name": "United Kingdom", "code": "GB", "lat": 51.5, "lng": -0.1, "gdp": 3070, "region": "Europe",
           "exports": {"total": 468, "top": ["Gold", "Cars", "Gas Turbines", "Crude Petroleum", "Packaged Medicaments"]},
           "imports": {"total": 690, "top": ["Gold", "Cars", "Crude Petroleum", "Refined Petroleum", "Packaged Medicaments"]},
           "trade_partners": ["US", "DE", "CN", "NL", "FR", "IE", "BE", "IT", "NO", "CH"],
           "commodities": {"oil": 0.08, "energy": 0.10, "semiconductors": 0.08, "grain": 0.05, "metals": 0.08, "vehicles": 0.12, "pharma": 0.18, "tech": 0.15}},
    "IN": {"name": "India", "code": "IN", "lat": 28.6, "lng": 77.2, "gdp": 3390, "region": "South Asia",
           "exports": {"total": 453, "top": ["Refined Petroleum", "Diamonds", "Packaged Medicaments", "Rice", "Jewelry"]},
           "imports": {"total": 635, "top": ["Crude Petroleum", "Gold", "Coal", "Diamonds", "LNG"]},
           "trade_partners": ["US", "CN", "AE", "SA", "SG", "HK", "DE", "GB", "JP", "KR"],
           "commodities": {"oil": 0.18, "energy": 0.12, "semiconductors": 0.08, "grain": 0.15, "metals": 0.08, "vehicles": 0.06, "pharma": 0.20, "tech": 0.10}},
    "FR": {"name": "France", "code": "FR", "lat": 48.9, "lng": 2.3, "gdp": 2780, "region": "Europe",
           "exports": {"total": 617, "top": ["Aircraft", "Packaged Medicaments", "Cars", "Wine", "Gas Turbines"]},
           "imports": {"total": 714, "top": ["Crude Petroleum", "Cars", "Refined Petroleum", "Packaged Medicaments", "Computers"]},
           "trade_partners": ["DE", "US", "IT", "ES", "BE", "GB", "NL", "CN", "CH", "PL"],
           "commodities": {"oil": 0.05, "energy": 0.10, "semiconductors": 0.10, "grain": 0.12, "metals": 0.05, "vehicles": 0.08, "pharma": 0.15, "tech": 0.20}},
    "KR": {"name": "South Korea", "code": "KR", "lat": 37.6, "lng": 127.0, "gdp": 1665, "region": "East Asia",
           "exports": {"total": 644, "top": ["Integrated Circuits", "Cars", "Refined Petroleum", "Ships", "Vehicle Parts"]},
           "imports": {"total": 615, "top": ["Crude Petroleum", "Integrated Circuits", "LNG", "Refined Petroleum", "Coal"]},
           "trade_partners": ["CN", "US", "JP", "VN", "TW", "DE", "AU", "SG", "MY", "IN"],
           "commodities": {"oil": 0.08, "energy": 0.12, "semiconductors": 0.40, "grain": 0.03, "metals": 0.10, "vehicles": 0.12, "pharma": 0.03, "tech": 0.12}},
    "BR": {"name": "Brazil", "code": "BR", "lat": -15.8, "lng": -47.9, "gdp": 1920, "region": "South America",
           "exports": {"total": 334, "top": ["Soybeans", "Iron Ore", "Crude Petroleum", "Sugar", "Poultry"]},
           "imports": {"total": 219, "top": ["Refined Petroleum", "Vehicle Parts", "Fertilizers", "Crude Petroleum", "Integrated Circuits"]},
           "trade_partners": ["CN", "US", "AR", "NL", "DE", "JP", "CL", "MX", "IN", "KR"],
           "commodities": {"oil": 0.05, "energy": 0.05, "semiconductors": 0.03, "grain": 0.35, "metals": 0.20, "vehicles": 0.03, "pharma": 0.02, "tech": 0.02}},
    "CA": {"name": "Canada", "code": "CA", "lat": 45.4, "lng": -75.7, "gdp": 2140, "region": "North America",
           "exports": {"total": 502, "top": ["Crude Petroleum", "Cars", "Gold", "Refined Petroleum", "Wood"]},
           "imports": {"total": 472, "top": ["Cars", "Vehicle Parts", "Computers", "Delivery Trucks", "Refined Petroleum"]},
           "trade_partners": ["US", "CN", "GB", "JP", "MX", "DE", "KR", "FR", "IT", "NL"],
           "commodities": {"oil": 0.25, "energy": 0.10, "semiconductors": 0.05, "grain": 0.10, "metals": 0.12, "vehicles": 0.05, "pharma": 0.03, "tech": 0.03}},
    "AU": {"name": "Australia", "code": "AU", "lat": -35.3, "lng": 149.1, "gdp": 1675, "region": "Oceania",
           "exports": {"total": 342, "top": ["Iron Ore", "Coal", "LNG", "Gold", "Aluminium"]},
           "imports": {"total": 260, "top": ["Refined Petroleum", "Cars", "Computers", "Delivery Trucks", "Crude Petroleum"]},
           "trade_partners": ["CN", "JP", "US", "KR", "IN", "SG", "NZ", "GB", "TH", "MY"],
           "commodities": {"oil": 0.05, "energy": 0.15, "semiconductors": 0.02, "grain": 0.08, "metals": 0.35, "vehicles": 0.02, "pharma": 0.01, "tech": 0.02}},
    "RU": {"name": "Russia", "code": "RU", "lat": 55.8, "lng": 37.6, "gdp": 2240, "region": "Europe/Asia",
           "exports": {"total": 532, "top": ["Crude Petroleum", "Refined Petroleum", "LNG", "Coal", "Wheat"]},
           "imports": {"total": 259, "top": ["Cars", "Packaged Medicaments", "Computers", "Vehicle Parts", "Telephones"]},
           "trade_partners": ["CN", "IN", "TR", "DE", "NL", "BY", "KZ", "KR", "IT", "JP"],
           "commodities": {"oil": 0.40, "energy": 0.15, "semiconductors": 0.02, "grain": 0.10, "metals": 0.10, "vehicles": 0.02, "pharma": 0.01, "tech": 0.02}},
    "SA": {"name": "Saudi Arabia", "code": "SA", "lat": 24.7, "lng": 46.7, "gdp": 1108, "region": "Middle East",
           "exports": {"total": 326, "top": ["Crude Petroleum", "Refined Petroleum", "Ethylene Polymers", "Propylene Polymers", "Acyclic Alcohols"]},
           "imports": {"total": 153, "top": ["Cars", "Broadcasting Equipment", "Refined Petroleum", "Gold", "Computers"]},
           "trade_partners": ["CN", "IN", "JP", "KR", "US", "AE", "EG", "SG", "TW", "TH"],
           "commodities": {"oil": 0.55, "energy": 0.15, "semiconductors": 0.01, "grain": 0.02, "metals": 0.03, "vehicles": 0.02, "pharma": 0.01, "tech": 0.01}},
    "SG": {"name": "Singapore", "code": "SG", "lat": 1.3, "lng": 103.8, "gdp": 397, "region": "Southeast Asia",
           "exports": {"total": 516, "top": ["Integrated Circuits", "Refined Petroleum", "Gold", "Gas Turbines", "Computers"]},
           "imports": {"total": 492, "top": ["Integrated Circuits", "Refined Petroleum", "Crude Petroleum", "Gold", "Gas Turbines"]},
           "trade_partners": ["CN", "MY", "US", "TW", "HK", "JP", "KR", "ID", "TH", "IN"],
           "commodities": {"oil": 0.10, "energy": 0.10, "semiconductors": 0.35, "grain": 0.02, "metals": 0.05, "vehicles": 0.03, "pharma": 0.05, "tech": 0.15}},
    "AE": {"name": "UAE", "code": "AE", "lat": 24.5, "lng": 54.4, "gdp": 507, "region": "Middle East",
           "exports": {"total": 424, "top": ["Crude Petroleum", "Refined Petroleum", "Gold", "Diamonds", "Broadcasting Equipment"]},
           "imports": {"total": 380, "top": ["Gold", "Broadcasting Equipment", "Cars", "Jewelry", "Computers"]},
           "trade_partners": ["IN", "CN", "SA", "US", "JP", "GB", "DE", "TR", "CH", "KR"],
           "commodities": {"oil": 0.30, "energy": 0.15, "semiconductors": 0.05, "grain": 0.03, "metals": 0.05, "vehicles": 0.03, "pharma": 0.02, "tech": 0.05}},
    "TW": {"name": "Taiwan", "code": "TW", "lat": 25.0, "lng": 121.5, "gdp": 790, "region": "East Asia",
           "exports": {"total": 446, "top": ["Integrated Circuits", "Computers", "Office Machine Parts", "Refined Petroleum", "LEDs"]},
           "imports": {"total": 358, "top": ["Integrated Circuits", "Crude Petroleum", "Machinery", "Iron Ore", "Computers"]},
           "trade_partners": ["CN", "US", "JP", "KR", "SG", "MY", "DE", "VN", "TH", "HK"],
           "commodities": {"oil": 0.05, "energy": 0.07, "semiconductors": 0.60, "grain": 0.02, "metals": 0.05, "vehicles": 0.03, "pharma": 0.02, "tech": 0.10}},
    "MX": {"name": "Mexico", "code": "MX", "lat": 19.4, "lng": -99.1, "gdp": 1322, "region": "North America",
           "exports": {"total": 578, "top": ["Cars", "Vehicle Parts", "Computers", "Delivery Trucks", "Crude Petroleum"]},
           "imports": {"total": 505, "top": ["Refined Petroleum", "Vehicle Parts", "Integrated Circuits", "Computers", "Electrical Transformers"]},
           "trade_partners": ["US", "CN", "DE", "JP", "KR", "CA", "BR", "IT", "MY", "TW"],
           "commodities": {"oil": 0.05, "energy": 0.08, "semiconductors": 0.10, "grain": 0.05, "metals": 0.08, "vehicles": 0.25, "pharma": 0.05, "tech": 0.10}},
    "NL": {"name": "Netherlands", "code": "NL", "lat": 52.4, "lng": 4.9, "gdp": 1009, "region": "Europe",
           "exports": {"total": 836, "top": ["Refined Petroleum", "Computers", "Packaged Medicaments", "Broadcasting Equipment", "Flowers"]},
           "imports": {"total": 758, "top": ["Crude Petroleum", "Refined Petroleum", "Computers", "Broadcasting Equipment", "Cars"]},
           "trade_partners": ["DE", "BE", "US", "FR", "GB", "CN", "IT", "ES", "PL", "RU"],
           "commodities": {"oil": 0.10, "energy": 0.10, "semiconductors": 0.15, "grain": 0.08, "metals": 0.05, "vehicles": 0.08, "pharma": 0.12, "tech": 0.10}},
    "TR": {"name": "Turkey", "code": "TR", "lat": 39.9, "lng": 32.9, "gdp": 905, "region": "Middle East/Europe",
           "exports": {"total": 254, "top": ["Cars", "Gold", "Vehicle Parts", "Delivery Trucks", "Iron/Steel"]},
           "imports": {"total": 364, "top": ["Gold", "Crude Petroleum", "Refined Petroleum", "Iron/Steel", "Cars"]},
           "trade_partners": ["DE", "RU", "CN", "US", "GB", "IT", "FR", "ES", "NL", "IN"],
           "commodities": {"oil": 0.10, "energy": 0.12, "semiconductors": 0.05, "grain": 0.08, "metals": 0.12, "vehicles": 0.10, "pharma": 0.05, "tech": 0.05}},
    "EG": {"name": "Egypt", "code": "EG", "lat": 30.0, "lng": 31.2, "gdp": 476, "region": "Africa/Middle East",
           "exports": {"total": 52, "top": ["Refined Petroleum", "Crude Petroleum", "Gold", "LNG", "Nitrogenous Fertilizers"]},
           "imports": {"total": 81, "top": ["Wheat", "Refined Petroleum", "Crude Petroleum", "Cars", "Corn"]},
           "trade_partners": ["CN", "US", "SA", "TR", "IT", "DE", "RU", "IN", "AE", "KR"],
           "commodities": {"oil": 0.10, "energy": 0.10, "semiconductors": 0.02, "grain": 0.30, "metals": 0.05, "vehicles": 0.05, "pharma": 0.03, "tech": 0.03}},
    # Additional countries
    "IT": {"name": "Italy", "code": "IT", "lat": 42.5, "lng": 12.6, "gdp": 2010, "region": "Europe",
           "exports": {"total": 632, "top": ["Packaged Medicaments", "Cars", "Refined Petroleum", "Vehicle Parts", "Valves"]},
           "imports": {"total": 601, "top": ["Crude Petroleum", "Cars", "Packaged Medicaments", "Natural Gas", "Vehicle Parts"]},
           "trade_partners": ["DE", "FR", "CN", "US", "ES", "NL", "BE", "GB", "CH", "TR"],
           "commodities": {"oil": 0.10, "energy": 0.08, "semiconductors": 0.05, "grain": 0.08, "metals": 0.10, "vehicles": 0.18, "pharma": 0.15, "tech": 0.08}},
    "ES": {"name": "Spain", "code": "ES", "lat": 40.5, "lng": -3.7, "gdp": 1398, "region": "Europe",
           "exports": {"total": 394, "top": ["Cars", "Refined Petroleum", "Vehicle Parts", "Packaged Medicaments", "Citrus"]},
           "imports": {"total": 428, "top": ["Crude Petroleum", "Cars", "Vehicle Parts", "Packaged Medicaments", "Refined Petroleum"]},
           "trade_partners": ["FR", "DE", "IT", "PT", "GB", "US", "CN", "NL", "BE", "TR"],
           "commodities": {"oil": 0.12, "energy": 0.10, "semiconductors": 0.04, "grain": 0.10, "metals": 0.08, "vehicles": 0.20, "pharma": 0.08, "tech": 0.06}},
    "ID": {"name": "Indonesia", "code": "ID", "lat": -5.0, "lng": 120.0, "gdp": 1319, "region": "Southeast Asia",
           "exports": {"total": 292, "top": ["Coal", "Palm Oil", "Iron/Steel", "Natural Gas", "Nickel"]},
           "imports": {"total": 230, "top": ["Refined Petroleum", "Crude Petroleum", "Telephones", "Iron/Steel", "Wheat"]},
           "trade_partners": ["CN", "US", "JP", "SG", "IN", "MY", "KR", "TH", "AU", "VN"],
           "commodities": {"oil": 0.12, "energy": 0.20, "semiconductors": 0.03, "grain": 0.12, "metals": 0.18, "vehicles": 0.05, "pharma": 0.03, "tech": 0.05}},
    "TH": {"name": "Thailand", "code": "TH", "lat": 15.9, "lng": 101.0, "gdp": 535, "region": "Southeast Asia",
           "exports": {"total": 287, "top": ["Cars", "Computers", "Delivery Trucks", "Refined Petroleum", "Rubber"]},
           "imports": {"total": 268, "top": ["Crude Petroleum", "Integrated Circuits", "Iron/Steel", "Gold", "Computers"]},
           "trade_partners": ["CN", "US", "JP", "VN", "MY", "AU", "SG", "IN", "ID", "KR"],
           "commodities": {"oil": 0.10, "energy": 0.08, "semiconductors": 0.12, "grain": 0.10, "metals": 0.08, "vehicles": 0.20, "pharma": 0.04, "tech": 0.08}},
    "VN": {"name": "Vietnam", "code": "VN", "lat": 14.1, "lng": 108.3, "gdp": 408, "region": "Southeast Asia",
           "exports": {"total": 371, "top": ["Broadcasting Equipment", "Telephones", "Footwear", "Integrated Circuits", "Textile"]},
           "imports": {"total": 332, "top": ["Integrated Circuits", "Telephones", "Refined Petroleum", "Iron/Steel", "Fabric"]},
           "trade_partners": ["US", "CN", "KR", "JP", "TH", "DE", "NL", "MY", "IN", "TW"],
           "commodities": {"oil": 0.05, "energy": 0.05, "semiconductors": 0.20, "grain": 0.08, "metals": 0.10, "vehicles": 0.05, "pharma": 0.03, "tech": 0.25}},
    "ZA": {"name": "South Africa", "code": "ZA", "lat": -30.6, "lng": 22.9, "gdp": 405, "region": "Africa",
           "exports": {"total": 124, "top": ["Gold", "Platinum", "Iron Ore", "Coal", "Diamonds"]},
           "imports": {"total": 113, "top": ["Crude Petroleum", "Refined Petroleum", "Cars", "Computers", "Packaged Medicaments"]},
           "trade_partners": ["CN", "US", "DE", "GB", "IN", "JP", "NL", "BW", "MZ", "AU"],
           "commodities": {"oil": 0.08, "energy": 0.12, "semiconductors": 0.02, "grain": 0.06, "metals": 0.40, "vehicles": 0.08, "pharma": 0.04, "tech": 0.03}},
    "NG": {"name": "Nigeria", "code": "NG", "lat": 9.1, "lng": 8.7, "gdp": 477, "region": "Africa",
           "exports": {"total": 56, "top": ["Crude Petroleum", "LNG", "Cocoa", "Rubber", "Sesame"]},
           "imports": {"total": 52, "top": ["Refined Petroleum", "Wheat", "Cars", "Sugar", "Plastics"]},
           "trade_partners": ["IN", "ES", "US", "FR", "NL", "CN", "ZA", "GB", "IT", "CA"],
           "commodities": {"oil": 0.55, "energy": 0.15, "semiconductors": 0.01, "grain": 0.08, "metals": 0.05, "vehicles": 0.03, "pharma": 0.02, "tech": 0.02}},
    "AR": {"name": "Argentina", "code": "AR", "lat": -38.4, "lng": -63.6, "gdp": 632, "region": "South America",
           "exports": {"total": 88, "top": ["Soybeans", "Corn", "Delivery Trucks", "Wheat", "Vehicle Parts"]},
           "imports": {"total": 73, "top": ["Cars", "Refined Petroleum", "Vehicle Parts", "Broadcasting Equipment", "Soybeans"]},
           "trade_partners": ["BR", "CN", "US", "CL", "IN", "DE", "VN", "NL", "ES", "IT"],
           "commodities": {"oil": 0.08, "energy": 0.08, "semiconductors": 0.02, "grain": 0.40, "metals": 0.10, "vehicles": 0.12, "pharma": 0.04, "tech": 0.03}},
    "CL": {"name": "Chile", "code": "CL", "lat": -35.7, "lng": -71.5, "gdp": 301, "region": "South America",
           "exports": {"total": 98, "top": ["Copper Ore", "Refined Copper", "Fish", "Wine", "Wood Pulp"]},
           "imports": {"total": 86, "top": ["Crude Petroleum", "Cars", "Refined Petroleum", "Broadcasting Equipment", "Computers"]},
           "trade_partners": ["CN", "US", "JP", "KR", "BR", "DE", "NL", "ES", "AR", "IN"],
           "commodities": {"oil": 0.05, "energy": 0.05, "semiconductors": 0.02, "grain": 0.08, "metals": 0.50, "vehicles": 0.05, "pharma": 0.03, "tech": 0.03}},
    "CO": {"name": "Colombia", "code": "CO", "lat": 4.6, "lng": -74.1, "gdp": 343, "region": "South America",
           "exports": {"total": 57, "top": ["Crude Petroleum", "Coal", "Coffee", "Gold", "Flowers"]},
           "imports": {"total": 62, "top": ["Refined Petroleum", "Cars", "Broadcasting Equipment", "Corn", "Packaged Medicaments"]},
           "trade_partners": ["US", "CN", "MX", "BR", "EC", "DE", "TR", "CL", "IN", "JP"],
           "commodities": {"oil": 0.30, "energy": 0.15, "semiconductors": 0.01, "grain": 0.12, "metals": 0.08, "vehicles": 0.05, "pharma": 0.04, "tech": 0.03}},
    "PE": {"name": "Peru", "code": "PE", "lat": -9.2, "lng": -75.0, "gdp": 242, "region": "South America",
           "exports": {"total": 63, "top": ["Copper Ore", "Gold", "Refined Copper", "Zinc Ore", "Iron Ore"]},
           "imports": {"total": 52, "top": ["Refined Petroleum", "Crude Petroleum", "Cars", "Broadcasting Equipment", "Corn"]},
           "trade_partners": ["CN", "US", "KR", "JP", "CA", "BR", "DE", "CH", "ES", "IN"],
           "commodities": {"oil": 0.08, "energy": 0.05, "semiconductors": 0.01, "grain": 0.08, "metals": 0.50, "vehicles": 0.04, "pharma": 0.03, "tech": 0.02}},
    "IL": {"name": "Israel", "code": "IL", "lat": 31.0, "lng": 34.8, "gdp": 525, "region": "Middle East",
           "exports": {"total": 67, "top": ["Diamonds", "Integrated Circuits", "Packaged Medicaments", "Medical Instruments", "Telephones"]},
           "imports": {"total": 96, "top": ["Crude Petroleum", "Cars", "Diamonds", "Integrated Circuits", "Refined Petroleum"]},
           "trade_partners": ["US", "CN", "DE", "GB", "IN", "NL", "TR", "BE", "IT", "FR"],
           "commodities": {"oil": 0.10, "energy": 0.05, "semiconductors": 0.25, "grain": 0.03, "metals": 0.05, "vehicles": 0.05, "pharma": 0.22, "tech": 0.20}},
    "QA": {"name": "Qatar", "code": "QA", "lat": 25.4, "lng": 51.2, "gdp": 221, "region": "Middle East",
           "exports": {"total": 95, "top": ["LNG", "Crude Petroleum", "Refined Petroleum", "Ethylene Polymers", "Aluminium"]},
           "imports": {"total": 35, "top": ["Cars", "Aircraft", "Gold", "Broadcasting Equipment", "Packaged Medicaments"]},
           "trade_partners": ["JP", "CN", "KR", "IN", "GB", "SG", "US", "TH", "TW", "DE"],
           "commodities": {"oil": 0.30, "energy": 0.45, "semiconductors": 0.01, "grain": 0.02, "metals": 0.05, "vehicles": 0.02, "pharma": 0.01, "tech": 0.02}},
    "UA": {"name": "Ukraine", "code": "UA", "lat": 48.4, "lng": 31.2, "gdp": 161, "region": "Europe",
           "exports": {"total": 41, "top": ["Corn", "Sunflower Oil", "Iron Ore", "Wheat", "Iron/Steel"]},
           "imports": {"total": 55, "top": ["Refined Petroleum", "Cars", "Packaged Medicaments", "Coal", "Natural Gas"]},
           "trade_partners": ["CN", "PL", "RO", "TR", "DE", "IT", "IN", "EG", "ES", "NL"],
           "commodities": {"oil": 0.05, "energy": 0.08, "semiconductors": 0.02, "grain": 0.40, "metals": 0.20, "vehicles": 0.03, "pharma": 0.03, "tech": 0.03}},
    "IR": {"name": "Iran", "code": "IR", "lat": 32.4, "lng": 53.7, "gdp": 388, "region": "Middle East",
           "exports": {"total": 74, "top": ["Crude Petroleum", "Ethylene Polymers", "Iron/Steel", "Refined Petroleum", "Methanol"]},
           "imports": {"total": 55, "top": ["Corn", "Rice", "Soybeans", "Telephones", "Sunflower Oil"]},
           "trade_partners": ["CN", "TR", "AE", "IN", "IQ", "KR", "DE", "JP", "IT", "RU"],
           "commodities": {"oil": 0.50, "energy": 0.15, "semiconductors": 0.01, "grain": 0.08, "metals": 0.10, "vehicles": 0.03, "pharma": 0.02, "tech": 0.02}},
    "PL": {"name": "Poland", "code": "PL", "lat": 52.0, "lng": 19.1, "gdp": 688, "region": "Europe",
           "exports": {"total": 354, "top": ["Vehicle Parts", "Cars", "Furniture", "Computers", "Video Displays"]},
           "imports": {"total": 337, "top": ["Crude Petroleum", "Cars", "Vehicle Parts", "Packaged Medicaments", "Computers"]},
           "trade_partners": ["DE", "CZ", "FR", "GB", "IT", "US", "NL", "CN", "SK", "BE"],
           "commodities": {"oil": 0.08, "energy": 0.10, "semiconductors": 0.08, "grain": 0.08, "metals": 0.10, "vehicles": 0.20, "pharma": 0.06, "tech": 0.10}},
    "SE": {"name": "Sweden", "code": "SE", "lat": 62.0, "lng": 15.0, "gdp": 585, "region": "Europe",
           "exports": {"total": 201, "top": ["Refined Petroleum", "Cars", "Packaged Medicaments", "Vehicle Parts", "Paper"]},
           "imports": {"total": 191, "top": ["Cars", "Crude Petroleum", "Refined Petroleum", "Broadcasting Equipment", "Computers"]},
           "trade_partners": ["DE", "NO", "FI", "DK", "US", "GB", "NL", "CN", "FR", "PL"],
           "commodities": {"oil": 0.08, "energy": 0.10, "semiconductors": 0.08, "grain": 0.04, "metals": 0.15, "vehicles": 0.18, "pharma": 0.12, "tech": 0.12}},
    "NO": {"name": "Norway", "code": "NO", "lat": 64.0, "lng": 12.0, "gdp": 579, "region": "Europe",
           "exports": {"total": 185, "top": ["Crude Petroleum", "Natural Gas", "Fish", "Refined Petroleum", "Aluminium"]},
           "imports": {"total": 102, "top": ["Cars", "Broadcasting Equipment", "Computers", "Refined Petroleum", "Packaged Medicaments"]},
           "trade_partners": ["GB", "DE", "SE", "NL", "FR", "US", "CN", "DK", "BE", "FI"],
           "commodities": {"oil": 0.35, "energy": 0.25, "semiconductors": 0.03, "grain": 0.04, "metals": 0.12, "vehicles": 0.03, "pharma": 0.03, "tech": 0.05}},
    "MY": {"name": "Malaysia", "code": "MY", "lat": 4.2, "lng": 101.7, "gdp": 407, "region": "Southeast Asia",
           "exports": {"total": 299, "top": ["Integrated Circuits", "Refined Petroleum", "Palm Oil", "LNG", "Rubber"]},
           "imports": {"total": 263, "top": ["Integrated Circuits", "Refined Petroleum", "Crude Petroleum", "Broadcasting Equipment", "Computers"]},
           "trade_partners": ["SG", "CN", "US", "JP", "TH", "HK", "TW", "IN", "KR", "ID"],
           "commodities": {"oil": 0.12, "energy": 0.12, "semiconductors": 0.25, "grain": 0.08, "metals": 0.05, "vehicles": 0.05, "pharma": 0.03, "tech": 0.12}},
    "IQ": {"name": "Iraq", "code": "IQ", "lat": 33.2, "lng": 43.7, "gdp": 264, "region": "Middle East",
           "exports": {"total": 115, "top": ["Crude Petroleum", "Refined Petroleum", "Gold", "Dates", "Petroleum Coke"]},
           "imports": {"total": 53, "top": ["Broadcasting Equipment", "Cars", "Refined Petroleum", "Wheat", "Jewelry"]},
           "trade_partners": ["CN", "IN", "KR", "US", "GR", "IT", "TR", "EG", "JO", "AE"],
           "commodities": {"oil": 0.65, "energy": 0.10, "semiconductors": 0.01, "grain": 0.05, "metals": 0.03, "vehicles": 0.03, "pharma": 0.02, "tech": 0.01}},
}

# ─── Trade Routes ───
TRADE_ROUTES = [
    # OIL
    {"from": "SA", "to": "CN", "type": "sea", "volume": 298, "commodity": "Crude Oil", "category": "oil"},
    {"from": "SA", "to": "JP", "type": "sea", "volume": 187, "commodity": "Crude Oil", "category": "oil"},
    {"from": "SA", "to": "IN", "type": "sea", "volume": 214, "commodity": "Crude Oil", "category": "oil"},
    {"from": "RU", "to": "CN", "type": "road", "volume": 190, "commodity": "Crude Oil", "category": "oil"},
    {"from": "RU", "to": "IN", "type": "sea", "volume": 95, "commodity": "Crude Oil", "category": "oil"},
    {"from": "CA", "to": "US", "type": "road", "volume": 352, "commodity": "Crude Oil", "category": "oil"},
    {"from": "AE", "to": "IN", "type": "sea", "volume": 112, "commodity": "Crude Oil", "category": "oil"},
    {"from": "SA", "to": "KR", "type": "sea", "volume": 142, "commodity": "Crude Oil", "category": "oil"},
    {"from": "AE", "to": "JP", "type": "sea", "volume": 98, "commodity": "Crude Oil", "category": "oil"},
    {"from": "BR", "to": "CN", "type": "sea", "volume": 85, "commodity": "Crude Oil", "category": "oil"},
    # GAS/ENERGY
    {"from": "RU", "to": "DE", "type": "road", "volume": 78, "commodity": "Natural Gas", "category": "energy"},
    {"from": "AU", "to": "JP", "type": "sea", "volume": 156, "commodity": "LNG", "category": "energy"},
    {"from": "US", "to": "JP", "type": "sea", "volume": 89, "commodity": "LNG", "category": "energy"},
    {"from": "SG", "to": "CN", "type": "sea", "volume": 134, "commodity": "Refined Petroleum", "category": "energy"},
    {"from": "NL", "to": "DE", "type": "road", "volume": 198, "commodity": "Refined Petroleum", "category": "energy"},
    {"from": "EG", "to": "TR", "type": "sea", "volume": 22, "commodity": "LNG", "category": "energy"},
    {"from": "AU", "to": "CN", "type": "sea", "volume": 110, "commodity": "Coal", "category": "energy"},
    {"from": "US", "to": "GB", "type": "sea", "volume": 45, "commodity": "LNG", "category": "energy"},
    # SEMICONDUCTORS
    {"from": "TW", "to": "US", "type": "air", "volume": 178, "commodity": "Advanced Chips", "category": "semiconductors"},
    {"from": "TW", "to": "CN", "type": "sea", "volume": 156, "commodity": "Integrated Circuits", "category": "semiconductors"},
    {"from": "KR", "to": "CN", "type": "sea", "volume": 145, "commodity": "Memory Chips", "category": "semiconductors"},
    {"from": "CN", "to": "US", "type": "sea", "volume": 536, "commodity": "Electronics", "category": "semiconductors"},
    {"from": "CN", "to": "DE", "type": "sea", "volume": 98, "commodity": "Electronics", "category": "semiconductors"},
    {"from": "TW", "to": "JP", "type": "sea", "volume": 89, "commodity": "Chips", "category": "semiconductors"},
    {"from": "TW", "to": "KR", "type": "sea", "volume": 67, "commodity": "Chips", "category": "semiconductors"},
    {"from": "NL", "to": "TW", "type": "air", "volume": 52, "commodity": "Lithography Machines", "category": "semiconductors"},
    # GRAIN/AGRICULTURE
    {"from": "US", "to": "CN", "type": "sea", "volume": 585, "commodity": "Soybeans", "category": "grain"},
    {"from": "BR", "to": "CN", "type": "sea", "volume": 198, "commodity": "Soybeans", "category": "grain"},
    {"from": "RU", "to": "EG", "type": "sea", "volume": 35, "commodity": "Wheat", "category": "grain"},
    {"from": "US", "to": "MX", "type": "road", "volume": 65, "commodity": "Corn", "category": "grain"},
    {"from": "FR", "to": "EG", "type": "sea", "volume": 28, "commodity": "Wheat", "category": "grain"},
    {"from": "IN", "to": "AE", "type": "sea", "volume": 42, "commodity": "Rice", "category": "grain"},
    # METALS & MINERALS
    {"from": "AU", "to": "CN", "type": "sea", "volume": 245, "commodity": "Iron Ore", "category": "metals"},
    {"from": "BR", "to": "CN", "type": "sea", "volume": 120, "commodity": "Iron Ore", "category": "metals"},
    {"from": "AU", "to": "JP", "type": "sea", "volume": 78, "commodity": "Iron Ore", "category": "metals"},
    {"from": "CN", "to": "US", "type": "sea", "volume": 56, "commodity": "Rare Earths", "category": "metals"},
    {"from": "CA", "to": "US", "type": "road", "volume": 48, "commodity": "Nickel/Copper", "category": "metals"},
    # VEHICLES
    {"from": "DE", "to": "US", "type": "sea", "volume": 161, "commodity": "Automobiles", "category": "vehicles"},
    {"from": "JP", "to": "US", "type": "sea", "volume": 134, "commodity": "Automobiles", "category": "vehicles"},
    {"from": "KR", "to": "US", "type": "sea", "volume": 112, "commodity": "Automobiles", "category": "vehicles"},
    {"from": "MX", "to": "US", "type": "road", "volume": 382, "commodity": "Auto Parts", "category": "vehicles"},
    {"from": "DE", "to": "CN", "type": "sea", "volume": 88, "commodity": "Automobiles", "category": "vehicles"},
    {"from": "JP", "to": "AU", "type": "sea", "volume": 45, "commodity": "Automobiles", "category": "vehicles"},
    # PHARMA
    {"from": "IN", "to": "US", "type": "air", "volume": 87, "commodity": "Generic Drugs", "category": "pharma"},
    {"from": "DE", "to": "US", "type": "air", "volume": 62, "commodity": "Pharmaceuticals", "category": "pharma"},
    {"from": "FR", "to": "US", "type": "air", "volume": 48, "commodity": "Vaccines", "category": "pharma"},
    {"from": "GB", "to": "US", "type": "air", "volume": 55, "commodity": "Biotech", "category": "pharma"},
    {"from": "IN", "to": "GB", "type": "air", "volume": 32, "commodity": "Generic Drugs", "category": "pharma"},
    # TECH
    {"from": "CN", "to": "US", "type": "air", "volume": 95, "commodity": "Telecom Equipment", "category": "tech"},
    {"from": "CN", "to": "IN", "type": "sea", "volume": 72, "commodity": "Solar Panels", "category": "tech"},
    {"from": "US", "to": "GB", "type": "air", "volume": 76, "commodity": "Aircraft/Aerospace", "category": "tech"},
    {"from": "FR", "to": "US", "type": "air", "volume": 68, "commodity": "Aircraft/Aerospace", "category": "tech"},
    {"from": "SG", "to": "US", "type": "air", "volume": 44, "commodity": "Data Center Equipment", "category": "tech"},
    {"from": "JP", "to": "CN", "type": "sea", "volume": 58, "commodity": "Industrial Robots", "category": "tech"},
    # NEW ROUTES - connecting new countries
    # Oil
    {"from": "NG", "to": "IN", "type": "sea", "volume": 75, "commodity": "Crude Oil", "category": "oil"},
    {"from": "NG", "to": "ES", "type": "sea", "volume": 42, "commodity": "Crude Oil", "category": "oil"},
    {"from": "NO", "to": "GB", "type": "sea", "volume": 95, "commodity": "Crude Oil", "category": "oil"},
    {"from": "NO", "to": "DE", "type": "sea", "volume": 68, "commodity": "Crude Oil", "category": "oil"},
    {"from": "IR", "to": "CN", "type": "sea", "volume": 130, "commodity": "Crude Oil", "category": "oil"},
    {"from": "CO", "to": "US", "type": "sea", "volume": 55, "commodity": "Crude Oil", "category": "oil"},
    {"from": "IQ", "to": "IN", "type": "sea", "volume": 88, "commodity": "Crude Oil", "category": "oil"},
    # Gas/Energy
    {"from": "QA", "to": "JP", "type": "sea", "volume": 120, "commodity": "LNG", "category": "energy"},
    {"from": "QA", "to": "KR", "type": "sea", "volume": 85, "commodity": "LNG", "category": "energy"},
    {"from": "NO", "to": "DE", "type": "road", "volume": 62, "commodity": "Natural Gas", "category": "energy"},
    {"from": "ID", "to": "CN", "type": "sea", "volume": 55, "commodity": "Coal", "category": "energy"},
    {"from": "ID", "to": "JP", "type": "sea", "volume": 45, "commodity": "LNG", "category": "energy"},
    # Semiconductors
    {"from": "MY", "to": "US", "type": "air", "volume": 65, "commodity": "Chips", "category": "semiconductors"},
    {"from": "MY", "to": "CN", "type": "sea", "volume": 48, "commodity": "Integrated Circuits", "category": "semiconductors"},
    {"from": "VN", "to": "US", "type": "sea", "volume": 72, "commodity": "Electronics", "category": "semiconductors"},
    {"from": "IL", "to": "US", "type": "air", "volume": 38, "commodity": "Chip Design IP", "category": "semiconductors"},
    # Grain
    {"from": "UA", "to": "EG", "type": "sea", "volume": 42, "commodity": "Wheat", "category": "grain"},
    {"from": "AR", "to": "CN", "type": "sea", "volume": 55, "commodity": "Soybeans", "category": "grain"},
    {"from": "TH", "to": "CN", "type": "sea", "volume": 38, "commodity": "Rice", "category": "grain"},
    {"from": "ID", "to": "IN", "type": "sea", "volume": 45, "commodity": "Palm Oil", "category": "grain"},
    # Metals
    {"from": "CL", "to": "CN", "type": "sea", "volume": 85, "commodity": "Copper", "category": "metals"},
    {"from": "PE", "to": "CN", "type": "sea", "volume": 62, "commodity": "Copper Ore", "category": "metals"},
    {"from": "ZA", "to": "CN", "type": "sea", "volume": 55, "commodity": "Platinum/Gold", "category": "metals"},
    {"from": "ID", "to": "CN", "type": "sea", "volume": 42, "commodity": "Nickel", "category": "metals"},
    # Vehicles
    {"from": "IT", "to": "US", "type": "sea", "volume": 45, "commodity": "Luxury Cars", "category": "vehicles"},
    {"from": "ES", "to": "FR", "type": "road", "volume": 55, "commodity": "Automobiles", "category": "vehicles"},
    {"from": "PL", "to": "DE", "type": "road", "volume": 68, "commodity": "Auto Parts", "category": "vehicles"},
    {"from": "TH", "to": "AU", "type": "sea", "volume": 35, "commodity": "Pickup Trucks", "category": "vehicles"},
    # Pharma
    {"from": "IL", "to": "US", "type": "air", "volume": 28, "commodity": "Biotech", "category": "pharma"},
    {"from": "SE", "to": "US", "type": "air", "volume": 32, "commodity": "Pharmaceuticals", "category": "pharma"},
    {"from": "IN", "to": "ZA", "type": "sea", "volume": 22, "commodity": "Generic Drugs", "category": "pharma"},
    # Tech
    {"from": "SE", "to": "US", "type": "air", "volume": 28, "commodity": "Telecom Equipment", "category": "tech"},
    {"from": "VN", "to": "US", "type": "sea", "volume": 55, "commodity": "Consumer Electronics", "category": "tech"},
    {"from": "IL", "to": "IN", "type": "air", "volume": 22, "commodity": "Defense Tech", "category": "tech"},
    {"from": "CN", "to": "ID", "type": "sea", "volume": 42, "commodity": "Solar Panels", "category": "tech"},
    {"from": "CN", "to": "NG", "type": "sea", "volume": 28, "commodity": "Telecom Infrastructure", "category": "tech"},
]

# ─── Bottleneck Data ───
BOTTLENECKS = [
    {"id": "suez", "name": "Suez Canal", "lat": 30.58, "lng": 32.27, "daily_trade_value": 9.6,
     "routes_affected": 42, "risk_score": 0.72, "description": "12% of global trade passes through here. Closure adds 10-15 days to Europe-Asia routes."},
    {"id": "hormuz", "name": "Strait of Hormuz", "lat": 26.57, "lng": 56.25, "daily_trade_value": 21.5,
     "routes_affected": 28, "risk_score": 0.85, "description": "21% of global oil consumption transits daily. Critical for LNG exports from Qatar."},
    {"id": "malacca", "name": "Strait of Malacca", "lat": 2.5, "lng": 101.5, "daily_trade_value": 5.3,
     "routes_affected": 35, "risk_score": 0.65, "description": "25% of global shipping passes through. Key route for China's energy imports."},
    {"id": "panama", "name": "Panama Canal", "lat": 9.08, "lng": -79.68, "daily_trade_value": 3.2,
     "routes_affected": 22, "risk_score": 0.45, "description": "5% of global trade. Drought conditions limiting capacity since 2023."},
    {"id": "taiwan_strait", "name": "Taiwan Strait", "lat": 24.0, "lng": 119.5, "daily_trade_value": 7.8,
     "routes_affected": 30, "risk_score": 0.78, "description": "88% of world's largest container ships transit annually. Critical semiconductor supply chain."},
    {"id": "bosporus", "name": "Bosporus Strait", "lat": 41.12, "lng": 29.05, "daily_trade_value": 2.1,
     "routes_affected": 15, "risk_score": 0.55, "description": "Major grain and oil transit point connecting Black Sea to Mediterranean."},
]

# ─── Endpoints ───
@api_router.get("/")
async def root():
    return {"message": "Aegis Globe API", "version": "1.0.0"}

@api_router.get("/countries")
async def get_countries():
    return list(COUNTRIES_DATA.values())

@api_router.get("/countries/{code}")
async def get_country(code: str):
    c = COUNTRIES_DATA.get(code.upper())
    if not c:
        raise HTTPException(status_code=404, detail="Country not found")
    return c

@api_router.get("/trade-routes")
async def get_trade_routes(country: Optional[str] = None, category: Optional[str] = None):
    routes = TRADE_ROUTES
    if country:
        country = country.upper()
        routes = [r for r in routes if r["from"] == country or r["to"] == country]
    if category:
        routes = [r for r in routes if r["category"] == category]
    return routes

@api_router.get("/bottlenecks")
async def get_bottlenecks():
    return BOTTLENECKS

# ─── Strike Simulation Engine ───
@api_router.post("/simulate/strike")
async def simulate_strike(input: StrikeInput):
    target = COUNTRIES_DATA.get(input.country_code.upper())
    if not target:
        raise HTTPException(status_code=404, detail="Country not found")

    code = input.country_code.upper()
    timeline_multipliers = {"1week": 0.08, "1month": 0.33, "1year": 1.0}
    mult = timeline_multipliers.get(input.timeline, 0.33)

    # Direct impact: total trade stoppage
    direct_export_loss = target["exports"]["total"] * mult
    direct_import_loss = target["imports"]["total"] * mult

    # Find affected trade routes
    affected_routes = [r for r in TRADE_ROUTES if r["from"] == code or r["to"] == code]
    if input.commodity_filter:
        affected_routes = [r for r in affected_routes if r["category"] == input.commodity_filter]

    # Calculate indirect/cascade effects
    cascade_effects = []
    affected_countries = set()
    for route in affected_routes:
        partner_code = route["to"] if route["from"] == code else route["from"]
        partner = COUNTRIES_DATA.get(partner_code)
        if partner:
            affected_countries.add(partner_code)
            # Calculate dependency weight
            partner_total_trade = partner["exports"]["total"] + partner["imports"]["total"]
            dependency = route["volume"] / partner_total_trade if partner_total_trade > 0 else 0
            cost_impact = route["volume"] * mult * (1 + dependency)
            cascade_effects.append({
                "country_code": partner_code,
                "country_name": partner["name"],
                "dependency_weight": round(dependency, 4),
                "trade_volume_at_risk": round(route["volume"] * mult, 1),
                "estimated_cost_impact": round(cost_impact, 1),
                "commodity": route["commodity"],
                "route_type": route["type"],
                "severity": "critical" if dependency > 0.1 else "high" if dependency > 0.05 else "moderate"
            })

    # Second-order effects (country C depends on country B which depends on target)
    second_order = []
    for affected_code in affected_countries:
        affected_data = COUNTRIES_DATA.get(affected_code)
        if affected_data:
            for partner_code in affected_data.get("trade_partners", [])[:5]:
                if partner_code != code and partner_code not in affected_countries:
                    partner = COUNTRIES_DATA.get(partner_code)
                    if partner:
                        indirect_routes = [r for r in TRADE_ROUTES if
                                          (r["from"] == affected_code and r["to"] == partner_code) or
                                          (r["from"] == partner_code and r["to"] == affected_code)]
                        for ir in indirect_routes:
                            cost = ir["volume"] * mult * 0.3  # 30% spillover
                            second_order.append({
                                "country_code": partner_code,
                                "country_name": partner["name"],
                                "via_country": affected_data["name"],
                                "estimated_spillover": round(cost, 1),
                                "commodity": ir["commodity"],
                                "severity": "low"
                            })

    # Bottleneck impact
    bottleneck_impacts = []
    for bn in BOTTLENECKS:
        # Check if target country's routes pass through this bottleneck
        relevance = 0
        if code in ["SA", "AE", "IN", "EG"] and bn["id"] in ["suez", "hormuz"]:
            relevance = 0.8
        elif code in ["CN", "JP", "KR", "TW", "SG"] and bn["id"] in ["malacca", "taiwan_strait"]:
            relevance = 0.7
        elif code in ["US", "BR", "MX", "CA"] and bn["id"] in ["panama"]:
            relevance = 0.5
        elif code in ["RU", "TR", "EG"] and bn["id"] in ["bosporus", "suez"]:
            relevance = 0.6
        if relevance > 0:
            bottleneck_impacts.append({
                "bottleneck": bn["name"],
                "relevance_score": relevance,
                "daily_trade_at_risk": round(bn["daily_trade_value"] * relevance, 1),
                "risk_multiplier": round(bn["risk_score"] * relevance, 2)
            })

    # Top commodities at risk
    commodities_at_risk = {}
    for route in affected_routes:
        cat = route["category"]
        if cat not in commodities_at_risk:
            commodities_at_risk[cat] = {"volume": 0, "routes": 0}
        commodities_at_risk[cat]["volume"] += route["volume"] * mult
        commodities_at_risk[cat]["routes"] += 1
    top_commodities = [{"category": k, "volume_at_risk": round(v["volume"], 1), "routes_affected": v["routes"]}
                       for k, v in sorted(commodities_at_risk.items(), key=lambda x: -x[1]["volume"])]

    return {
        "target": {"code": code, "name": target["name"], "gdp": target["gdp"]},
        "timeline": input.timeline,
        "direct_impact": {
            "export_loss_billion": round(direct_export_loss, 1),
            "import_loss_billion": round(direct_import_loss, 1),
            "total_trade_disruption": round(direct_export_loss + direct_import_loss, 1)
        },
        "cascade_effects": sorted(cascade_effects, key=lambda x: -x["estimated_cost_impact"]),
        "second_order_effects": second_order[:10],
        "bottleneck_impacts": bottleneck_impacts,
        "commodities_at_risk": top_commodities,
        "affected_routes": len(affected_routes),
        "affected_countries": len(affected_countries),
        "total_estimated_cost": round(
            direct_export_loss + direct_import_loss + sum(c["estimated_cost_impact"] for c in cascade_effects), 1
        )
    }

# ─── News / Sentiment ───
@api_router.get("/news/{country_code}")
async def get_country_news(country_code: str):
    code = country_code.upper()
    country = COUNTRIES_DATA.get(code)
    if not country:
        raise HTTPException(status_code=404, detail="Country not found")

    # Check cache first (12h)
    cache_key = f"news_{code}"
    cached = await db.news_cache.find_one({"key": cache_key}, {"_id": 0})
    if cached:
        cache_time = datetime.fromisoformat(cached["cached_at"])
        if datetime.now(timezone.utc) - cache_time < timedelta(hours=12):
            return cached["data"]

    # Fetch from World News API
    try:
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            params = {
                "text": f"{country['name']} trade sanctions conflict economy",
                "source-countries": code.lower(),
                "language": "en",
                "number": 10,
                "api-key": WORLD_NEWS_API_KEY
            }
            response = await http_client.get("https://api.worldnewsapi.com/search-news", params=params)
            if response.status_code == 200:
                data = response.json()
                articles = data.get("news", [])
            else:
                logger.warning(f"News API returned {response.status_code}")
                articles = []
    except Exception as e:
        logger.error(f"News API error: {e}")
        articles = []

    # Fallback mock news if API fails
    if not articles:
        import random
        mock_headlines = {
            "US": [
                {"title": f"US trade policy shifts may impact {random.choice(['semiconductor', 'energy', 'agriculture'])} exports", "sentiment_hint": "negative"},
                {"title": "Federal Reserve signals steady rates amid global trade tensions", "sentiment_hint": "neutral"},
                {"title": "US manufacturing output exceeds Q3 expectations", "sentiment_hint": "positive"},
            ],
            "CN": [
                {"title": "China ramps up semiconductor self-sufficiency amid supply chain concerns", "sentiment_hint": "neutral"},
                {"title": "Beijing announces new trade corridors through Belt and Road Initiative", "sentiment_hint": "positive"},
                {"title": "Trade tensions create uncertainty for Chinese tech exports", "sentiment_hint": "negative"},
            ],
            "RU": [
                {"title": "Russian energy exports redirected to Asian markets amid sanctions", "sentiment_hint": "negative"},
                {"title": "Sanctions impact continues to reshape Russian trade patterns", "sentiment_hint": "negative"},
                {"title": "Moscow seeks alternative payment systems for commodity trade", "sentiment_hint": "neutral"},
            ],
        }
        default_headlines = [
            {"title": f"{country['name']} trade balance shifts amid global economic uncertainty", "sentiment_hint": "neutral"},
            {"title": f"Economic outlook for {country['name']} remains mixed as commodity prices fluctuate", "sentiment_hint": "neutral"},
            {"title": f"{country['name']} strengthens bilateral trade agreements with key partners", "sentiment_hint": "positive"},
            {"title": f"Supply chain disruptions affect {country['name']} import capacity", "sentiment_hint": "negative"},
            {"title": f"{country['name']} GDP forecast revised amid changing trade dynamics", "sentiment_hint": "neutral"},
        ]
        headlines = mock_headlines.get(code, default_headlines)
        for h in headlines:
            articles.append({
                "title": h["title"],
                "text": h["title"],
                "url": "",
                "publish_date": datetime.now(timezone.utc).isoformat(),
                "author": "Aegis Analysis"
            })

    # Analyze sentiment
    analyzed = []
    total_compound = 0
    for i, art in enumerate(articles[:10]):
        text = f"{art.get('title', '')} {art.get('text', '')[:500]}"
        scores = sentiment_analyzer.polarity_scores(text)
        sentiment = "positive" if scores["compound"] > 0.05 else "negative" if scores["compound"] < -0.05 else "neutral"
        total_compound += scores["compound"]
        analyzed.append({
            "title": art.get("title", ""),
            "url": art.get("url", ""),
            "publish_date": art.get("publish_date", ""),
            "source": art.get("author", "Unknown"),
            "sentiment": sentiment,
            "compound_score": round(scores["compound"], 3),
            "image": art.get("image", "")
        })

    volatility_score = round(abs(total_compound / max(len(analyzed), 1)), 2)
    negative_pct = round(len([a for a in analyzed if a["sentiment"] == "negative"]) / max(len(analyzed), 1) * 100)

    result = {
        "country_code": code,
        "country_name": country["name"],
        "articles": analyzed,
        "volatility_score": volatility_score,
        "negative_percentage": negative_pct,
        "warning_level": "critical" if negative_pct >= 80 else "high" if negative_pct >= 60 else "moderate" if negative_pct >= 40 else "low",
        "fetched_at": datetime.now(timezone.utc).isoformat()
    }

    # Cache it
    await db.news_cache.update_one(
        {"key": cache_key},
        {"$set": {"key": cache_key, "data": result, "cached_at": datetime.now(timezone.utc).isoformat()}},
        upsert=True
    )
    return result

# ─── FX Rates ───
@api_router.get("/fx/rates")
async def get_fx_rates(base: str = "USD", targets: str = "EUR,GBP,JPY,CNY,INR,BRL,KRW,AUD,CAD,SGD"):
    # Check cache (1h)
    cache_key = f"fx_{base}_{targets}"
    cached = await db.fx_cache.find_one({"key": cache_key}, {"_id": 0})
    if cached:
        cache_time = datetime.fromisoformat(cached["cached_at"])
        if datetime.now(timezone.utc) - cache_time < timedelta(hours=1):
            return cached["data"]

    target_list = [t.strip() for t in targets.split(",")]
    rates = {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as http_client:
            for target in target_list[:5]:  # Limit to 5 to stay in free tier
                url = f"https://www.alphavantage.co/query?function=CURRENCY_EXCHANGE_RATE&from_currency={base}&to_currency={target}&apikey={ALPHA_VANTAGE_KEY}"
                resp = await http_client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    rate_data = data.get("Realtime Currency Exchange Rate", {})
                    if rate_data:
                        rates[target] = {
                            "rate": float(rate_data.get("5. Exchange Rate", 0)),
                            "bid": float(rate_data.get("8. Bid Price", 0)),
                            "ask": float(rate_data.get("9. Ask Price", 0)),
                        }
    except Exception as e:
        logger.error(f"Alpha Vantage error: {e}")

    # Fallback rates if API fails
    fallback = {"EUR": 0.92, "GBP": 0.79, "JPY": 149.5, "CNY": 7.24, "INR": 83.1, "BRL": 4.97, "KRW": 1328.0, "AUD": 1.53, "CAD": 1.36, "SGD": 1.34}
    for t in target_list:
        if t not in rates and t in fallback:
            rates[t] = {"rate": fallback[t], "bid": fallback[t] * 0.999, "ask": fallback[t] * 1.001}

    result = {"base": base, "rates": rates, "timestamp": datetime.now(timezone.utc).isoformat()}

    await db.fx_cache.update_one(
        {"key": cache_key},
        {"$set": {"key": cache_key, "data": result, "cached_at": datetime.now(timezone.utc).isoformat()}},
        upsert=True
    )
    return result

# ─── Watchlist ───
@api_router.get("/watchlist")
async def get_watchlist(user=Depends(get_current_user)):
    items = await db.watchlists.find({"user_id": user["user_id"]}, {"_id": 0}).to_list(100)
    return items

@api_router.post("/watchlist")
async def add_watchlist(input: WatchlistInput, user=Depends(get_current_user)):
    item = {
        "id": str(uuid.uuid4()),
        "user_id": user["user_id"],
        "name": input.name,
        "route_from": input.route_from.upper(),
        "route_to": input.route_to.upper(),
        "commodity": input.commodity,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    await db.watchlists.insert_one(item)
    item.pop("_id", None)
    return item

@api_router.delete("/watchlist/{item_id}")
async def delete_watchlist(item_id: str, user=Depends(get_current_user)):
    result = await db.watchlists.delete_one({"id": item_id, "user_id": user["user_id"]})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"deleted": True}

# ─── Commodities ───
@api_router.get("/commodities")
async def get_commodities():
    return [
        {"id": "oil", "name": "Crude Oil", "color": "#ff6b00", "items": ["Crude Oil", "Bitumen", "Heavy Crude", "Light Sweet Crude"]},
        {"id": "energy", "name": "Gas & LNG", "color": "#ff3b30", "items": ["Natural Gas", "LNG", "Refined Petroleum", "Coal"]},
        {"id": "semiconductors", "name": "Semiconductors", "color": "#00f3ff", "items": ["Integrated Circuits", "Memory Chips", "Processors", "LEDs", "Lithography Machines"]},
        {"id": "grain", "name": "Agriculture", "color": "#ffcc00", "items": ["Wheat", "Soybeans", "Corn", "Rice", "Sugar"]},
        {"id": "metals", "name": "Metals & Minerals", "color": "#007aff", "items": ["Iron Ore", "Rare Earths", "Nickel", "Copper", "Aluminium"]},
        {"id": "vehicles", "name": "Vehicles & Auto", "color": "#a855f7", "items": ["Automobiles", "Auto Parts", "Trucks", "Electric Vehicles"]},
        {"id": "pharma", "name": "Pharmaceuticals", "color": "#34d399", "items": ["Generic Drugs", "Vaccines", "Biotech", "Medical Devices"]},
        {"id": "tech", "name": "Technology", "color": "#ec4899", "items": ["Telecom Equipment", "Solar Panels", "Aircraft/Aerospace", "Industrial Robots", "Data Center Equipment"]},
    ]

app.include_router(api_router)
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
