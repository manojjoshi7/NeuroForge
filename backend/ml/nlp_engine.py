"""
nlp_engine.py
-------------
Document से Text निकालना, Chunks बनाना, TF-IDF + Cosine Similarity से Search करना।
कोई LLM या API Key इस्तेमाल नहीं होती।
"""

import hashlib 
# Python में hashlib एक built-in library है, जिसका उपयोग किसी भी data का Hash (Digital Fingerprint) बनाने के लिए किया जाता है
'''
Example
  import hashlib
  password = "manoj123"
  hashed_password = hashlib.sha256(
    password.encode()
  ).hexdigest()
 print(hashed_password)
'''
import io
# Python में io एक built-in module है। इसका उपयोग Memory के अंदर ही file जैसी operations perform करने के लिए किया जाता है, बिना actual disk पर file बनाए।
'''

इसे हम In-Memory File Operations भी कहते हैं।

उदाहरण के लिए:
  - Text को memory में file की तरह read/write करना।
  - PDF को memory में process करना।
  - CSV और Excel files को memory में handle करना।
  - FastAPI में uploaded files को process करना।
  - Machine Learning में in-memory data processing करना।

io.StringIO()
  इसका उपयोग String (Text) को file की तरह read/write करने के लिए होता है।

io.BytesIO() क्या है?
  इसका उपयोग Binary Data को memory में file की तरह handle करने के लिए होता है।  
'''
import json
import re

# Python में re एक built-in module है। इसका पूरा नाम Regular Expression है।
# इसका उपयोग किसी String या Text के अंदर से specific information को Search, Match, Extract, Replace और Validate करने के लिए किया जाता है।
# mportant Functions in re Module
# ******************************************************
# Function         |     उपयोग
# ======================================================
# 1- re.search()   |     पूरे text में pattern search
# 2- re.match()    |     String की शुरुआत में pattern match
# 3- re.findall()  |     सभी matching values निकालना
# 4- re.sub()      |     Text replace करना
# 5- re.split()    |	Pattern के आधार पर text split करना
# 6- re.compile()  |    Reusable regex pattern बनाना   
    
from dataclasses import dataclass, asdict

# dataclass - Data class बनाना | asdict - Object को dictionary बनाना

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
# TfidfVectorizer का उपयोग Text को Numerical (Numbers) में Convert करने के लिए किया जाता है, ताकि Machine Learning algorithms text को समझकर उस पर काम कर सकें।
# Machine Learning algorithms सीधे text जैसे "Python is easy" को समझ नहीं सकते। इसलिए हमें text को numerical features में convert करना पड़ता है।
# इसे Text Vectorization कहते हैं।
# TF-IDF क्या है?
# TF (Term Frequency): किसी word की एक document में कितनी बार occurrence हुई है
# IDF (Inverse Document Frequency): कोई word सभी documents में कितना common या rare है।


from sklearn.metrics.pairwise import cosine_similarity
# cosine_similarity का उपयोग दो या दो से अधिक Text Documents, Sentences या Numerical Vectors के बीच Similarity (समानता) पता करने के लिए किया जाता है।
# Cosine Similarity कैसे काम करता है?
# यह दो vectors के बीच angle (कोण) के cosine के आधार पर similarity calculate करता है।
#====================================================
# Score |	 Meaning
#====================================================
# 1-> 1.0	    | बिल्कुल समान दिशा
# 2-> 0.8	    | बहुत ज्यादा similar
# 3-> 0.5	    | कुछ similarity
# 4-> 0.0	    | कोई directional similarity नहीं
# 5-> 1.0	    | बिल्कुल opposite direction

# ******************************************************
# List vs Tuple – Difference
# =======================================================
# Feature          |	List |	Tuple
# Syntax           |	[]	 |   ()
# Mutable	       |    Yes  |	No
# Add item         |	Yes	 | No
# Remove item      |	Yes  |	No
# Update item	   |    Yes	 | No
# Duplicate values |	Yes  |	Yes
# Indexing         |	Yes  |	Yes
# Iteration	       |    Yes	 | Yes
# Dictionary key   |     No  |	Yes, if all elements are hashable
#************************************************************

# English + Hindi (Devanagari) दोनों के Words पकड़ने के लिए
TOKEN_RE = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())

# ----------------------------------------------------------------------
# 1. Text Extraction
# ----------------------------------------------------------------------
def extract_text(filename: str, data: bytes) -> str:
    """PDF, TXT या DOCX file के bytes से plain text निकालता है।"""
    name = filename.lower()

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages)

    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        
        # Tables में भी अक्सर FAQ / Policy होती है

        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)

    if name.endswith(".txt"):
        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {filename}")

# ----------------------------------------------------------------------
# 2. Chunking
# ----------------------------------------------------------------------
@dataclass
class Chunk:
    id: str        # text का hash: Re-upload करने पर भी Q-values वही रहते हैं
    source: str    # किस file से आया
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n") # इसका काम \r (Carriage Return) को \n (Newline) से replace करना है।
    text = re.sub(r"[ \t]+", " ", text) # इसका काम extra spaces और tabs को single space में बदलना है।
    text = re.sub(r"\n{3,}", "\n\n", text) # इसका काम तीन या उससे अधिक लगातार newlines को केवल दो newlines में बदलना है।
    return text.strip() # strip() का काम text की शुरुआत और अंत में मौजूद extra spaces, tabs और newline हटाना है।

def split_into_chunks(text: str, source: str, chunk_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """
    Text को Paragraph के आधार पर जोड़ते हुए लगभग `chunk_words` Words के Chunks बनाता है।
    बहुत लंबे Paragraph को Word-window (overlap के साथ) से तोड़ा जाता है।
    """
    text = clean_text(text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= chunk_words:
            pieces.append(para)
        else:
            step = max(1, chunk_words - overlap)
            for i in range(0, len(words), step):
                pieces.append(" ".join(words[i : i + chunk_words]))
                if i + chunk_words >= len(words):
                    break

    # सिर्फ़ बहुत छोटे Paragraphs (जैसे अकेला Heading) को अगले से जोड़ो।
    # सामान्य Paragraph अपना अलग Chunk रहता है, ताकि अलग Topics आपस में न मिलें।
    min_words = 8
    chunks_text: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for piece in pieces:
        n = len(piece.split())
        if buf and (buf_len >= min_words or buf_len + n > chunk_words):
            chunks_text.append("\n".join(buf))
            buf, buf_len = [], 0
        buf.append(piece)
        buf_len += n
    if buf:
        chunks_text.append("\n".join(buf))

    chunks = []
    for t in chunks_text:
        if len(t.split()) < 3:
            continue
        cid = hashlib.sha1(f"{source}::{t}".encode("utf-8")).hexdigest()[:10]
        chunks.append(Chunk(id=cid, source=source, text=t)) #यहाँ Chunk नाम का Object बनाया जा रहा है और उसे chunks List में Add किया जा रहा है।
    return chunks

# ----------------------------------------------------------------------
# 3. Knowledge Base (TF-IDF + Cosine Similarity)
# ----------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, store_path: str = "data/chunks.json"):
        self.store_path = Path(store_path)
        self.chunks: list[Chunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self._by_id: dict[str, Chunk] = {}
        self.load()

    # ---------- documents जोड़ना ----------
    def add_document(self, filename: str, data: bytes, chunk_words: int = 120, overlap: int = 20) -> int:
        text = extract_text(filename, data)
        new_chunks = split_into_chunks(text, filename, chunk_words, overlap)
        # उसी file का पुराना version हटाओ
        self.chunks = [c for c in self.chunks if c.source != filename]
        self.chunks.extend(new_chunks)
        self.build()
        self.save()
        return len(new_chunks)

    def remove_source(self, filename: str) -> None:
        self.chunks = [c for c in self.chunks if c.source != filename]
        self.build()
        self.save()

    def sources(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.chunks:
            out[c.source] = out.get(c.source, 0) + 1
        return out

    # ---------- TF-IDF Index ----------
    def build(self) -> None:
        self._by_id = {c.id: c for c in self.chunks}
        if not self.chunks:
            self.vectorizer, self.matrix = None, None
            return
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,         # tokenize() खुद lowercase करता है
            ngram_range=(1, 2),      # "refund policy" जैसे Phrases भी पकड़ में आएँ
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    # ---------- Search ----------
    def search(self, query: str, top_k: int = 5, min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        if self.vectorizer is None or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        order = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    # ---------- Save / Load ----------
    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if self.store_path.exists():
            with open(self.store_path, "r", encoding="utf-8") as f:
                self.chunks = [Chunk(**d) for d in json.load(f)]
            self.build()



