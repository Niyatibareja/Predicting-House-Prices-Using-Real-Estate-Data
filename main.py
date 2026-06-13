"""
@NiyatiBareja
api/main.py

FastAPI REST API for House Price Prediction.
Multicore: asyncio + ProcessPoolExecutor for non-blocking inference.
"""

import os, asyncio, logging, multiprocessing, pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from joblib import load

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = r"C:\Users\008\Downloads\Case Study 1\models\best_model.pkl"
LE_PATH    = r"C:\Users\008\Downloads\Case Study 1\models\label_encoders.pkl"
N_WORKERS  = max(1, multiprocessing.cpu_count() - 1)

_state: Dict[str, Any] = {}

#Condition & Location encoding maps (fallback hash-based)
CONDITION_MAP = {"New": 4, "Good": 3, "Fair": 2, "Poor": 1}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model …")
    _state["artifacts"] = load(MODEL_PATH)
    try:
        with open(LE_PATH, "rb") as f:
            _state["le_maps"] = pickle.load(f)
    except Exception:
        _state["le_maps"] = {}
    _state["executor"] = ProcessPoolExecutor(max_workers=N_WORKERS)
    logger.info(f"Ready. Model: {_state['artifacts']['model_name']}  |  Workers: {N_WORKERS}")
    yield
    _state["executor"].shutdown(wait=True)

app = FastAPI(
    title="🏠 House Price Prediction API",
    description="""
Predict residential property sale prices using a trained Gradient Boosting model.

**Model Performance (test set)**
- R² = 0.9821
- RMSE = $29,461
- MAPE = 5.1%

**Endpoints**
- `POST /predict` — single property
- `POST /predict/batch` — multiple properties (multicore)
- `GET /health` — service status
- `GET /model/info` — model metadata
""",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


#SCHEMAS 
class PropertyInput(BaseModel):
    Location:   str   = Field(..., example="CityA",  description="CityA / CityB / CityC / CityD")
    Size:       float = Field(..., gt=0, example=2000, description="Size in sq ft")
    Bedrooms:   int   = Field(..., ge=0, example=3)
    Bathrooms:  float = Field(..., ge=0, example=2.0)
    Year_Built: int   = Field(..., alias="Year Built", example=2005)
    Condition:  str   = Field(..., example="Good", description="New / Good / Fair / Poor")
    Type:       str   = Field(..., example="Single Family", description="Single Family / Townhouse / Condominium")
    Date_Sold:  str   = Field(..., alias="Date Sold",  example="2024-06-15", description="YYYY-MM-DD")

    class Config:
        populate_by_name = True


class PredictionOut(BaseModel):
    predicted_price: float
    model_name: str
    model_r2: float


class BatchRequest(BaseModel):
    properties: List[PropertyInput]


class BatchOut(BaseModel):
    predictions: List[float]
    count: int
    model_name: str



def _build_features(prop: dict, feature_names: list, le_maps: dict) -> np.ndarray:
    """Mirror preprocessing from 01_eda_and_preprocessing.py"""
    date = pd.to_datetime(prop.get("Date Sold", "2024-01-01"), errors="coerce")
    sale_year    = date.year  if not pd.isnull(date) else 2024
    sale_month   = date.month if not pd.isnull(date) else 1
    sale_quarter = date.quarter if not pd.isnull(date) else 1
    year_built   = int(prop.get("Year Built", 2000))
    prop_age     = max(0, sale_year - year_built)

    # Encode categoricals
    def encode(col, val):
        le = le_maps.get(col)
        if le is not None:
            val = str(val)
            if val in le.classes_:
                return int(le.transform([val])[0])
        return abs(hash(str(val))) % 1000

    row = {
        "Location":    encode("Location",  prop.get("Location", "CityA")),
        "Size":        float(prop.get("Size", 2000)),
        "Bedrooms":    int(prop.get("Bedrooms", 3)),
        "Bathrooms":   float(prop.get("Bathrooms", 2)),
        "Year Built":  year_built,
        "Condition":   encode("Condition", prop.get("Condition", "Good")),
        "Type":        encode("Type",      prop.get("Type", "Single Family")),
        "sale_year":   sale_year,
        "sale_month":  sale_month,
        "sale_quarter": sale_quarter,
        "property_age": prop_age,
    }
    return np.array([row.get(f, 0) for f in feature_names], dtype=float)


def _predict_worker(props: list, artifacts: dict, le_maps: dict) -> list:
    model  = artifacts["model"]
    feats  = artifacts["feature_names"]
    X = np.vstack([_build_features(p, feats, le_maps) for p in props])
    return np.expm1(model.predict(X)).tolist()



@app.get("/health", tags=["Ops"])
async def health():
    arts = _state.get("artifacts", {})
    return {"status": "ok", "model": arts.get("model_name"), "workers": N_WORKERS}


@app.get("/model/info", tags=["Ops"])
async def model_info():
    arts = _state.get("artifacts")
    if not arts:
        raise HTTPException(503, "Model not loaded")
    return {
        "model_name":   arts["model_name"],
        "test_r2":      arts.get("test_r2"),
        "test_rmse":    arts.get("test_rmse"),
        "test_mae":     arts.get("test_mae"),
        "features":     arts["feature_names"],
    }


@app.post("/predict", response_model=PredictionOut, tags=["Prediction"])
async def predict(prop: PropertyInput):
    arts    = _state.get("artifacts")
    le_maps = _state.get("le_maps", {})
    if not arts:
        raise HTTPException(503, "Model not loaded")
    d = prop.dict(by_alias=True)
    loop = asyncio.get_running_loop()
    prices = await loop.run_in_executor(
        _state["executor"], _predict_worker, [d], arts, le_maps)
    return PredictionOut(
        predicted_price=round(prices[0], 2),
        model_name=arts["model_name"],
        model_r2=arts.get("test_r2", 0),
    )


@app.post("/predict/batch", response_model=BatchOut, tags=["Prediction"])
async def predict_batch(req: BatchRequest):
    arts    = _state.get("artifacts")
    le_maps = _state.get("le_maps", {})
    if not arts:
        raise HTTPException(503, "Model not loaded")
    props = [p.dict(by_alias=True) for p in req.properties]
    if not props:
        return BatchOut(predictions=[], count=0, model_name=arts["model_name"])

    chunk_size = max(1, len(props) // N_WORKERS)
    chunks = [props[i:i+chunk_size] for i in range(0, len(props), chunk_size)]

    loop = asyncio.get_running_loop()
    futures = [loop.run_in_executor(_state["executor"], _predict_worker, c, arts, le_maps)
               for c in chunks]
    chunk_results = await asyncio.gather(*futures)
    prices = [round(p, 2) for chunk in chunk_results for p in chunk]
    return BatchOut(predictions=prices, count=len(prices), model_name=arts["model_name"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000,
                workers=N_WORKERS, log_level="info")
