from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import os
import pickle

import bcrypt
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from jose import JWTError, jwt
from pydantic import BaseModel, ConfigDict, EmailStr, Field
from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL and DATABASE_URL.startswith("mysql://"):
    DATABASE_URL = DATABASE_URL.replace("mysql://", "mysql+pymysql://", 1)

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing. Create backend/.env from .env.example.")
if not JWT_SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is missing. Create backend/.env from .env.example.")

MODELS_DIR = BASE_DIR / "models"
MODEL_PATHS = {
    "diabetes": MODELS_DIR / "diabetes_risk_model.pkl",
    "obesity": MODELS_DIR / "obesity_model.pkl",
    "hypertension": MODELS_DIR / "hypertension_model.pkl",
    "heart": MODELS_DIR / "heart_model.pkl",
}

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    predictions = relationship("Prediction", back_populates="user", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    disease_type = Column(String(32), nullable=False, index=True)
    input_data = Column(JSON, nullable=False)
    prediction = Column(String(32), nullable=False)
    probability = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    user = relationship("User", back_populates="predictions")


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict[str, Any]


class PredictionResponse(BaseModel):
    prediction: Any
    probability: float


class DiabetesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    HighBP: int = Field(..., ge=0, le=1)
    HighChol: int = Field(..., ge=0, le=1)
    CholCheck: int = Field(..., ge=0, le=1)
    BMI: float = Field(..., ge=10, le=60)
    Smoker: int = Field(..., ge=0, le=1)
    Stroke: int = Field(..., ge=0, le=1)
    HeartDiseaseorAttack: int = Field(..., ge=0, le=1)
    PhysActivity: int = Field(..., ge=0, le=1)
    Fruits: int = Field(..., ge=0, le=1)
    Veggies: int = Field(..., ge=0, le=1)
    HvyAlcoholConsump: int = Field(..., ge=0, le=1)
    AnyHealthcare: int = Field(..., ge=0, le=1)
    NoDocbcCost: int = Field(..., ge=0, le=1)
    GenHlth: int = Field(..., ge=1, le=5)
    MentHlth: int = Field(..., ge=0, le=30)
    PhysHlth: int = Field(..., ge=0, le=30)
    DiffWalk: int = Field(..., ge=0, le=1)
    Sex: int = Field(..., ge=0, le=1)
    Age: int = Field(..., ge=1, le=13)
    Education: int = Field(..., ge=1, le=6)
    Income: int = Field(..., ge=1, le=8)


class FlexibleDiseaseInput(BaseModel):
    model_config = ConfigDict(extra="allow")


app = FastAPI(title="VitaPro AI Backend", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8")[:72], password_hash.encode("utf-8"))


def create_access_token(user: User) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=JWT_EXPIRE_MINUTES)
    payload = {"sub": str(user.id), "email": user.email, "exp": expires_at}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def get_current_user(authorization: str = Header(...), db: Session = Depends(get_db)) -> User:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required")

    token = authorization.split(" ", 1)[1]

    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except (JWTError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Invalid token") from exc

    user = db.query(User).filter(User.id == user_id).first()

    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return user


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model file: {path}")

    with path.open("rb") as model_file:
        return pickle.load(model_file)


models = {name: load_model(path) for name, path in MODEL_PATHS.items()}

for model in models.values():
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

model_features = {
    name: list(getattr(model, "feature_names_in_", []))
    for name, model in models.items()
}


def enrich_diabetes_features(data: dict[str, Any]) -> dict[str, Any]:
    features = dict(data)

    bmi = float(features["BMI"])
    age = float(features["Age"])

    conditions = (
        int(features["HighBP"])
        + int(features["HighChol"])
        + int(features["Stroke"])
        + int(features["HeartDiseaseorAttack"])
    )

    lifestyle = (
        int(features["PhysActivity"])
        + int(features["Fruits"])
        + int(features["Veggies"])
        + int(1 - features["Smoker"])
        + int(1 - features["HvyAlcoholConsump"])
    )

    features.update(
        {
            "risk_score": conditions + int(features["DiffWalk"]) + int(features["GenHlth"] >= 4),
            "lifestyle_score": lifestyle,
            "is_overweight": int(bmi >= 25),
            "is_obese": int(bmi >= 30),
            "age_bmi_interaction": age * bmi,
            "critical_risk": int(conditions >= 2),
            "poor_health": int(features["GenHlth"] >= 4 or features["PhysHlth"] >= 15),
            "multiple_conditions": int(conditions >= 2),
        }
    )

    return features


def predict(disease_type: str, input_data: dict[str, Any]) -> tuple[Any, float]:
    model = models[disease_type]
    features = model_features[disease_type]

    model_input = enrich_diabetes_features(input_data) if disease_type == "diabetes" else input_data

    missing = [feature for feature in features if feature not in model_input]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "required_features": features,
            },
        )

    frame = pd.DataFrame(
        [[model_input[feature] for feature in features]],
        columns=features,
    )

    raw_prediction = model.predict(frame)[0]
    prediction = raw_prediction.item() if hasattr(raw_prediction, "item") else raw_prediction

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)[0]
        classes = list(getattr(model, "classes_", []))

        if len(classes) == 2 and 1 in classes:
            probability = float(probabilities[classes.index(1)])
        else:
            probability = float(max(probabilities))
    else:
        probability = float(prediction) if isinstance(prediction, (int, float)) else 0.0

    return prediction, max(0.0, min(1.0, probability))


def save_prediction(
    db: Session,
    user: User,
    disease_type: str,
    input_data: dict[str, Any],
    prediction: Any,
    probability: float,
) -> None:
    row = Prediction(
        user_id=user.id,
        disease_type=disease_type,
        input_data=input_data,
        prediction=str(prediction),
        probability=probability,
    )

    db.add(row)
    db.commit()


@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "database": "mysql",
        "models_loaded": sorted(models.keys()),
        "model_features": model_features,
    }


@app.post("/auth/register", response_model=AuthResponse)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email.lower()).first()

    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        name=payload.name,
        email=payload.email.lower(),
        password=hash_password(payload.password),
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return {
        "access_token": create_access_token(user),
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email,
        },
    }


@app.post("/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()

    if not user or not verify_password(payload.password, user.password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    return {
        "access_token": create_access_token(user),
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email,
        },
    }


@app.post("/predict/diabetes", response_model=PredictionResponse)
def predict_diabetes(
    payload: DiabetesInput,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = payload.model_dump()
    prediction, probability = predict("diabetes", data)
    save_prediction(db, user, "diabetes", data, prediction, probability)

    return {
        "prediction": prediction,
        "probability": probability,
    }


@app.post("/predict/obesity", response_model=PredictionResponse)
def predict_obesity(
    payload: FlexibleDiseaseInput,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = payload.model_dump()
    prediction, probability = predict("obesity", data)
    save_prediction(db, user, "obesity", data, prediction, probability)

    return {
        "prediction": prediction,
        "probability": probability,
    }


@app.post("/predict/hypertension", response_model=PredictionResponse)
def predict_hypertension(
    payload: FlexibleDiseaseInput,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = payload.model_dump()
    prediction, probability = predict("hypertension", data)
    save_prediction(db, user, "hypertension", data, prediction, probability)

    return {
        "prediction": prediction,
        "probability": probability,
    }


@app.post("/predict/heart", response_model=PredictionResponse)
def predict_heart(
    payload: FlexibleDiseaseInput,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = payload.model_dump()
    prediction, probability = predict("heart", data)
    save_prediction(db, user, "heart", data, prediction, probability)

    return {
        "prediction": prediction,
        "probability": probability,
    }
