"""
main.py : Customer Support Chatbot (FastAPI)
Run:  uvicorn app:app --reload
Open: http://127.0.0.1:8000
"""
import io

# Python में threading एक built-in module है, जिसका उपयोग एक ही program में multiple threads चलाने के लिए किया जाता है।
# आसान भाषा में समझें तो Threading की मदद से आप एक program में कई tasks को concurrently execute कर सकते हैं।
# उदाहरण के लिए:
# मान लीजिए आपकी application में तीन काम हैं:
# 1. API से data fetch करना।
# 2. Database से products निकालना।
# 3. किसी file को read करना।
# बिना threading के ये tasks एक के बाद एक execute हो सकते हैं। Threading की मदद से ये tasks overlap करके चल सकते हैं।

import threading
from uuid import uuid4
# Python में collections एक built-in module है, जो Python के normal data types जैसे list, tuple और dict के advanced alternatives और additional data structures provide करता है।
# आसान भाषा में कहें तो जब आपको list, dictionary या tuple से कुछ ज्यादा advanced functionality चाहिए, तब collections module उपयोगी होता है।
# collections के महत्वपूर्ण Classes
# ========================================================
# 1- Counter     | 	Items की counting करना
# 2- defaultdict |	 Default value वाली dictionary
# 3- deque       |   दोनों तरफ से fast insertion और deletion
# 4- namedtuple  |	Named fields वाला tuple
# 5- OrderedDict |	Dictionary में insertion order और अतिरिक्त ordering operations
# 6- ChainMap	  | Multiple dictionaries को एक साथ access करना
#=========================================================
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import FileResponse
from pydantic import BaseModel, Field



app = FastAPI(title="Customer Support Chatbot")

# Allow React frontend
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====== chat from upload document ========================
from ml.nlp_engine import KnowledgeBase
from ml.q_learning import QLearningSelector, detect_state

BASE_DIR = Path(__file__).parent
ALLOWED_TYPES = {".pdf", ".txt", ".docx"}
MAX_ANSWERS = 1000  # memory में इतने ही पुराने answers रखे जाते हैं
NO_ANSWER = "माफ़ कीजिए, मुझे इस सवाल का और कोई जवाब Documents में नहीं मिला। कृपया Support Team से संपर्क करें।"

# सभी users के लिए एक ही Knowledge Base और Q-Table
kb = KnowledgeBase(str(BASE_DIR / "data" / "chunks.json"))
selector = QLearningSelector(str(BASE_DIR / "data" / "q_table.json"))
answers: "OrderedDict[str, dict]" = OrderedDict()  # message_id -> feedback context

# threading.Lock() का उपयोग multiple threads के बीच shared data को सुरक्षित (protect) रखने के लिए किया जाता है।
lock = threading.Lock()

class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=2, le=10)
    min_score: float = Field(0.05, ge=0.0, le=0.5)


class FeedbackRequest(BaseModel):
    message_id: str
    reward: int


class Settings(BaseModel):
    alpha: float = Field(ge=0.05, le=1.0)
    epsilon: float = Field(ge=0.0, le=0.5)
    q_weight: float = Field(ge=0.0, le=1.0)

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)

# ----------------------------------------------------------------------
# Helpers  (lock के अंदर ही call करें)
# ----------------------------------------------------------------------
def make_answer(query: str, state: str, candidates: list, tried: list) -> dict:
    """Q-Learning से एक Chunk चुनकर Chat message बनाता है।"""
    # बीच में delete हुए documents के chunks हटा दें
    available = [(cid, sim) for cid, sim in candidates if kb.get_chunk(cid)]
    choice = selector.choose(state, available, exclude=set(tried))
    if choice is None:
        return {"message_id": None, "content": NO_ANSWER}

    chunk_id, sim, mode = choice
    chunk = kb.get_chunk(chunk_id)
    message_id = uuid4().hex
    answers[message_id] = {
        "query": query,
        "state": state,
        "chunk_id": chunk_id,
        "candidates": candidates,
        "tried": tried + [chunk_id],
    }
    while len(answers) > MAX_ANSWERS:
        answers.popitem(last=False)

    return {
        "message_id": message_id,
        "content": chunk.text,
        "source": chunk.source,
        "similarity": sim,
        "q_value": selector.q(state, chunk_id),
        "mode": mode,
        "state": state,
    }


def kb_status() -> dict:
    return {"sources": kb.sources(), "total_chunks": len(kb.chunks)}


# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


# ----------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------
@app.post("/api/chat")
def chat(req: ChatRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(400, "सवाल खाली है।")
    with lock:
        results = kb.search(query, top_k=req.top_k, min_score=req.min_score)
        candidates = [(c.id, s) for c, s in results]
        return make_answer(query, detect_state(query), candidates, tried=[])


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.reward not in (1, -1):
        raise HTTPException(400, "reward 1 या -1 होना चाहिए।")
    with lock:
        # pop करने से एक answer पर दो बार feedback नहीं दिया जा सकता
        ctx = answers.pop(req.message_id, None)
        if ctx is None:
            raise HTTPException(404, "यह answer expire हो चुका है या feedback पहले ही दर्ज है।")
        selector.update(ctx["state"], ctx["chunk_id"], req.reward)
        nxt = None
        if req.reward < 0:
            # 👎 मिला: अगला सबसे अच्छा Chunk दिखाओ
            nxt = make_answer(ctx["query"], ctx["state"], ctx["candidates"], ctx["tried"])
        return {"next": nxt}


# ----------------------------------------------------------------------
# Admin : Documents
# ----------------------------------------------------------------------
@app.get("/api/sources")
def get_sources():
    with lock:
        return kb_status()


@app.post("/api/documents")
def upload_documents(
    files: list[UploadFile] = File(...),
    chunk_words: int = Form(120, ge=50, le=300),
    overlap: int = Form(20, ge=0, le=60),
):
    if overlap >= chunk_words:
        raise HTTPException(400, "Overlap, chunk size से छोटा होना चाहिए।")
    results = []
    for f in files:
        name = Path(f.filename or "").name
        try:
            if Path(name).suffix.lower() not in ALLOWED_TYPES:
                raise ValueError("सिर्फ PDF, TXT, DOCX files चलेंगी।")
            data = f.file.read()
            with lock:
                n = kb.add_document(name, data, chunk_words, overlap)
            results.append({"name": name, "ok": True, "chunks": n})
        except Exception as e:
            results.append({"name": name, "ok": False, "error": str(e)})
    with lock:
        return {"results": results, **kb_status()}


@app.delete("/api/sources/{name:path}")
def delete_source(name: str):
    with lock:
        if name not in kb.sources():
            raise HTTPException(404, "Document नहीं मिला।")
        kb.remove_source(name)
        return kb_status()


# ----------------------------------------------------------------------
# Admin : Q-Learning
# ----------------------------------------------------------------------
def current_settings() -> dict:
    return {"alpha": selector.alpha, "epsilon": selector.epsilon, "q_weight": selector.q_weight}


@app.get("/api/settings")
def get_settings():
    return current_settings()


@app.put("/api/settings")
def update_settings(s: Settings):
    with lock:
        selector.alpha, selector.epsilon, selector.q_weight = s.alpha, s.epsilon, s.q_weight
        return current_settings()


@app.get("/api/qtable")
def qtable():
    rows = []
    with lock:
        for state, actions in selector.q_table.items():
            for cid, qv in actions.items():
                ch = kb.get_chunk(cid)
                rows.append({
                    "state": state,
                    "chunk_id": cid,
                    "source": ch.source if ch else "(हटाया गया)",
                    "preview": (ch.text[:80] + "…") if ch else "",
                    "q_value": qv,
                    "feedbacks": selector.visits.get(state, {}).get(cid, 0),
                })
    rows.sort(key=lambda r: (r["state"], -r["q_value"]))
    return rows


@app.post("/api/qtable/reset")
def reset_qtable():
    with lock:
        selector.reset()
        answers.clear()
    return {"ok": True}

# ====== End chat from upload document ========================

# ==== Start Product rag app =================================

from ml.product.rag import CSV_PATH, ProductRAG

rag = ProductRAG()
rag.load()

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)

@app.get("/api/product-rag-info")
def info():
    return rag.info()

@app.post("/api/product-rag-ask")
def ask(body: Question):
    with lock:
        return rag.search(body.question)

@app.post("/api/product-rag-train")
def train(file: UploadFile | None = File(None)):
    """Retrain on the saved CSV, or on an uploaded one."""
    global rag
    fresh = ProductRAG()
    try:
        with lock:
            data = file.file.read() if file else CSV_PATH.read_bytes()
            result = fresh.train(io.BytesIO(data))
            CSV_PATH.write_bytes(data)
        
    except Exception as e:
        raise HTTPException(400, f"Training failed: {e}")
    rag = fresh
    return result

# ======== suppervious machine learning algo ===============#
import pandas as pd
import joblib
import json
from ml.supervised_ml.training import train_dataset, predict_record
DATA_DIR = BASE_DIR / "data" / "supervised_ml" / "uploads"
ARTIFACT_DIR = BASE_DIR / "data" / "supervised_ml" / "artifacts"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    task: str = "auto"  # auto, classification, regression
    text_columns: list[str] = []
    ordinal_columns: list[str] = []
    ordinal_orders: dict[str, list[str]] = {}
    categorical_encoding: str = "onehot"  # onehot or ordinal
    text_vectorizer: str = "tfidf"  # tfidf or count

class PredictRequest(BaseModel):
    features: dict

@app.post("/api/upload-file-for-supervised-ml")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a CSV file.")
    dataset_id = uuid4().hex
    path = DATA_DIR / f"{dataset_id}.csv"
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(413, "CSV file must be 25 MB or smaller.")
    path.write_bytes(content)
    try:
        df = pd.read_csv(path)
    except Exception as exc:

        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read CSV: {exc}")
    if df.empty or len(df.columns) < 2:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "CSV must contain rows and at least two columns.")
    # Store column names and a small preview only; original CSV stays on disk.
    return {
        "dataset_id": dataset_id,
        "filename": file.filename,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "preview": json.loads(df.head(8).to_json(orient="records", date_format="iso"))
    }

@app.post("/api/train-for-supervised-ml")
def train(request: TrainRequest):
    csv_path = DATA_DIR / f"{request.dataset_id}.csv"
    if not csv_path.exists():
        raise HTTPException(404, "Uploaded dataset was not found. Please upload it again.")
    try:
        result = train_dataset(
            csv_path=csv_path,
            dataset_id=request.dataset_id,
            target=request.target,
            task=request.task,
            text_columns=request.text_columns,
            ordinal_columns=request.ordinal_columns,
            ordinal_orders=request.ordinal_orders,
            categorical_encoding=request.categorical_encoding,
            text_vectorizer=request.text_vectorizer,
            artifact_dir=ARTIFACT_DIR,
        )
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Training failed: {exc}")

@app.get("/api/results-for-supervised-ml/{dataset_id}")
def results(dataset_id: str):
    path = ARTIFACT_DIR / f"{dataset_id}_evaluation.json"
    if not path.exists():
        raise HTTPException(404, "No training results found for this dataset.")
    return json.loads(path.read_text())

@app.post("/api/predict-for-supervised-ml/{dataset_id}")
def predict(dataset_id: str, request: PredictRequest):
    path = ARTIFACT_DIR / f"{dataset_id}_bundle.joblib"
    if not path.exists():
        raise HTTPException(404, "Trained model not found.")
    try:
        bundle = joblib.load(path)
        return predict_record(bundle, request.features)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Prediction failed: {exc}")    



