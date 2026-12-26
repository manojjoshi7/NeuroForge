from fastapi import FastAPI, UploadFile, File,Form, HTTPException

from fastapi.middleware.cors import CORSMiddleware

# Form() क्या होता है?
# FastAPI में Form() का उपयोग HTML या React के फॉर्म से भेजी गई जानकारी (Data) को प्राप्त करने के लिए किया जाता है।
# उदाहरण के लिए, मान लीजिए आपके React फॉर्म में ये तीन चीजें हैं:
# - Username
# - Password
# - Age
# जब उपयोगकर्ता फॉर्म सबमिट करता है, तो ये जानकारी FastAPI तक पहुँचती है। FastAPI में इस जानकारी को प्राप्त करने के लिए Form() का उपयोग करते हैं।
# age: int = Form(20) तो Age नहीं भेजने पर उसकी डिफॉल्ट वैल्यू 20 होगी।
# FastAPI में UploadFile क्या होता है
# UploadFile FastAPI का एक विशेष क्लास है, जिसका उपयोग यूज़र द्वारा अपलोड की गई फाइल को प्राप्त करने और उसे पढ़ने के लिए किया जाता है।

from pathlib import Path
import shutil
import uuid

import pandas as pd
from ml.nlp_engine import KnowledgeBase
from ml.q_learning import QLearningSelector, detect_state

app = FastAPI(
    title="My First FastAPI",
    description="FastAPI Beginner Tutorial",
    version="1.0.0")

#----------------------------------------------------------------------
# Session Setup
# ----------------------------------------------------------------------

# Initialize KnowledgeBase
app.state.kb = KnowledgeBase("data/chunks.json")

# Initialize QLearningSelector
app.state.selector = QLearningSelector("data/q_table.json")

# Store user sessions
app.state.messages=[]

kb: KnowledgeBase = app.state.kb
selector: QLearningSelector = app.state.selector 

# Allow React frontend
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:8000"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
def home():

    return {
        "message": "Welcome to FastAPI",
        "status": "Success"
    }

# About API
@app.get("/about")
def about():

    return {
        "name": "FastAPI Tutorial",
        "language": "Python"
    }    
# Upload folder
UPLOAD_DIR = Path("data")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
# upload file
@app.post("/api/documents/upload")
async def upload(file: UploadFile = File(...),chunk_words: int = Form(120),overlap: int= Form(20)):

    # Allowed file extensions
    allowed_extensions = {".pdf", ".txt", ".docx"}

    try:

        # Get file extension
        file_extension = Path(file.filename).suffix.lower()

        # Validate extension
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Only PDF, TXT and DOCX files are allowed"
            )
        
        content = await file.read()
        kb.add_document(file.filename, content, chunk_words, overlap)

        return {
            "success": True,
            "name": file.filename,
            "extension": file_extension,
            "chunk_words": chunk_words,
            "overlap": overlap,
            "values":content
           
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        await file.close()              
     

            