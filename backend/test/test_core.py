"""Streamlit के बिना Core Logic (Extraction, TF-IDF, Q-Learning) की जाँच।"""
import io
import os
import shutil
# Python में shutil एक Built-in Library है, जिसका इस्तेमाल Files और Directories (Folders) को Manage करने के लिए किया जाता है।
# shutil का पूरा नाम Shell Utilities है।

# इसकी मदद से आप:
# 1. File Copy कर सकते हैं।
# 2. File Move कर सकते हैं।
# 3. Folder Copy कर सकते हैं।
# 4. Folder Delete कर सकते हैं।
# 5. ZIP Archive बना सकते हैं।
# 6. Disk की Storage Information प्राप्त कर सकते हैं।

import tempfile

from docx import Document

from ml.nlp_engine import KnowledgeBase
from ml.q_learning import QLearningSelector, detect_state

tmp = tempfile.mkdtemp()
try:
    kb  = KnowledgeBase(os.path.join(tmp, "chunks.json"))
    sel = QLearningSelector(os.path.join(tmp, "q.json"), epsilon=0.0, alpha=0.5, q_weight=0.3)
    
    
    # --- TXT ---
    with open("test/sample_faq.txt", "rb") as f:
        n_txt = kb.add_document("test/sample_faq.txt", f.read())
    print("TXT chunks:", n_txt)
    assert n_txt >= 5 # assert का मतलब है किसी condition (शर्त) को check करना।
    # अगर condition True है, तो program आगे execute होगा। अगर condition False है, तो Python AssertionError देगा और execution वहीं रुक जाएगा (जब तक exception handle न किया जाए)।
    
    # --- DOCX (अभी बनाकर) ---
    d = Document()
    d.add_paragraph("Gift Cards")
    d.add_paragraph("Gift cards never expire and can be used on any order. Balance can be checked in the Wallet section.")
    
    buf = io.BytesIO()
    d.save(buf)
    n_docx = kb.add_document("gift.docx", buf.getvalue())
    print("DOCX chunks:", n_docx)
    assert n_docx == 1
    
    # --- PDF (reportlab हो तो) ---
    try:
        from reportlab.pdfgen import canvas

        pbuf = io.BytesIO()
        c = canvas.Canvas(pbuf)
        c.drawString(72, 750, "Loyalty Points: earn 1 point for every 100 rupees spent.")
        c.save()
        n_pdf = kb.add_document("loyalty.pdf", pbuf.getvalue())
        print("PDF chunks:", n_pdf)
        
        assert n_pdf >= 1
    except ImportError:
        print("PDF test skipped (reportlab नहीं है)")

    # --- Retrieval ---
    for q in ["How do I get my money back?", "forgot password OTP", "रिफंड कितने दिन में मिलेगा", "how long does express delivery take"]:
        res = kb.search(q, top_k=3)
        print(f"\nQ: {q}  [state={detect_state(q)}]")
        for ch, s in res:
            print(f"   {s:.2f}  {ch.source}  | {ch.text[:60]!r}")
        assert res, f"No results for {q}"

    # --- Q-Learning ---
    q = "How do I get my refund?"
    state = detect_state(q)
    
    assert state == "refund_return", state
    cands = [(c.id, s) for c, s in kb.search(q, top_k=4)]
    first, sim, mode = sel.choose(state, cands)
    print("\nपहली पसंद:", kb.get_chunk(first).text[:50])

    # 👎 देने पर वह Chunk दोबारा पहले नहीं आना चाहिए
    for _ in range(2):
        sel.update(state, first, -1)
    second, _, _ = sel.choose(state, cands)
    print("👎 के बाद:", kb.get_chunk(second).text[:50])
    assert second != first, "👎 के बाद वही Chunk चुना गया"

    # 👍 देने पर वह Chunk ऊपर आना चाहिए
    for _ in range(3):
        sel.update(state, second, 1)
    third, _, _ = sel.choose(state, cands)
    assert third == second
    assert sel.q(state, second) > 0.8 and sel.q(state, first) < -0.5

    # JSON में Save/Load
    sel2 = QLearningSelector(os.path.join(tmp, "q.json"))
    
    assert sel2.q(state, second) == sel.q(state, second)
    print("\nQ-values:", {k: round(v, 2) for k, v in sel2.q_table[state].items()})

    # Exclude (👎 के बाद Retry)
    # के अंदर _ का मतलब है कि हमें उस Value की जरूरत नहीं है, इसलिए उसे Ignore कर रहे हैं।
    r = sel.choose(state, cands, exclude={c for c, _ in cands})
    assert r is None

    # Persisted chunks reload
    kb2 = KnowledgeBase(os.path.join(tmp, "chunks.json"))
    assert len(kb2.chunks) == len(kb.chunks)

    print("\n✅ सभी Tests पास")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
