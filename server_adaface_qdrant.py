# server_adaface_qdrant.py
import sys
import os
adaface_path = os.path.join(os.path.dirname(__file__), "AdaFace")
sys.path.insert(0, adaface_path)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
from base64 import b64decode
from io import BytesIO
from PIL import Image
import numpy as np
import torch
import uuid

from facenet_pytorch import MTCNN
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

# ---------------- CONFIG ----------------
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "faces"
EMBED_DIM = 512
TOPK = 5
THRESHOLD = 0.6
# -----------------------------------------

app = FastAPI(title="AdaFace + FastAPI + Qdrant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ---------- Thêm đường dẫn AdaFace vào sys.path ----------
adaface_path = os.path.join(os.path.dirname(__file__), "AdaFace")
sys.path.append(adaface_path)

# ---------- Load AdaFace model ----------
from adaface import AdaFace  # import trực tiếp từ folder AdaFace

MODEL_PATH = os.path.join(adaface_path, "pretrained/adaface_ir101_ms1mv3.pth")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"{MODEL_PATH} không tồn tại. Hãy tải model và đặt vào folder pretrained/")

print("Loading AdaFace model...")
adaface = AdaFace(arch="ir_101", device=device)
state = torch.load(MODEL_PATH, map_location=device)
adaface.load_state_dict(state["state_dict"])
adaface.eval()

# ---------- Setup MTCNN ----------
mtcnn = MTCNN(keep_all=False, device=device)

# ---------- Init Qdrant ----------
qclient = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
qclient.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
)

# ---------- Helper functions ----------
def decode_base64_image(b64str: str) -> Image.Image:
    return Image.open(BytesIO(b64decode(b64str))).convert("RGB")

def crop_face(img: Image.Image) -> Optional[np.ndarray]:
    face = mtcnn(img)
    if face is None:
        return None
    if isinstance(face, torch.Tensor):
        face = face.permute(1, 2, 0).cpu().numpy()
        face = (face * 255).astype(np.uint8)
    return face

def preprocess_adaface(face_np: np.ndarray) -> torch.Tensor:
    img = Image.fromarray(face_np).resize((112, 112))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    t = torch.tensor(arr).float()
    t = (t - 0.5) / 0.5
    return t.unsqueeze(0).to(device)

def get_embedding(face_np: np.ndarray) -> np.ndarray:
    t = preprocess_adaface(face_np)
    with torch.no_grad():
        emb, _ = adaface(t)
    return emb.squeeze().cpu().numpy().astype(np.float32)

# ----------- Request models -----------
class RegisterRequest(BaseModel):
    name: str
    image: str
    meta: Optional[Dict[str, Any]] = {}

class RecognizeRequest(BaseModel):
    image: str

# -------------- API endpoints --------------
@app.post("/face/register")
def register_face(req: RegisterRequest):
    pil = decode_base64_image(req.image)
    face = crop_face(pil)
    if face is None:
        raise HTTPException(400, "No face detected")
    emb = get_embedding(face)
    point_id = str(uuid.uuid4())
    payload = {"name": req.name, "meta": req.meta}
    point = PointStruct(id=point_id, vector=emb.tolist(), payload=payload)
    qclient.upsert(collection_name=COLLECTION_NAME, points=[point])
    return {"status": "ok", "id": point_id, "name": req.name}

@app.post("/face/recognize")
def recognize_face(req: RecognizeRequest):
    pil = decode_base64_image(req.image)
    face = crop_face(pil)
    if face is None:
        raise HTTPException(400, "No face detected")
    emb = get_embedding(face)
    hits = qclient.search(
        collection_name=COLLECTION_NAME,
        query_vector=emb.tolist(),
        limit=TOPK
    )
    if len(hits) == 0:
        return {"matched": False}
    best = hits[0]
    score = best.score
    if score < THRESHOLD:
        return {"matched": False}
    return {
        "matched": True,
        "name": best.payload.get("name"),
        "score": float(score),
        "payload": best.payload
    }

@app.get("/health")
def health():
    return {"status": "ok", "device": device}
