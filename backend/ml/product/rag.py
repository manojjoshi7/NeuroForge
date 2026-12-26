"""Retrieval + answer building for the product CSV. No LLM is used.

Training  : TF-IDF (words + character n-grams) fitted on every product row.
Retrieval : rules read exact conditions (price, stock, category, brand, sort),
            TF-IDF cosine similarity ranks by the remaining words.
Answer    : built from templates, so every value comes from the CSV.
"""
import re
# difflib एक built-in library है, जिसका उपयोग दो strings, text files या sequences के बीच differences (अंतर) पता करने के लिए किया जाता है।
from difflib import get_close_matches
#====================================================================
# Function	            |        उपयोग
#=====================================================================
# SequenceMatcher()     |	  दो sequences की similarity निकालना
# get_close_matches()	|     Similar words खोजना
# ndiff()	            |     दो texts में differences दिखाना
# unified_diff()	    |  Files या texts का unified difference दिखाना
# context_diff()	    | Context के साथ differences दिखाना
#=========================================================================
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import FeatureUnion

BASE = Path(__file__).parent.parent.parent

CSV_PATH = BASE / "data" / "product" / "products.csv"

MODEL_PATH = BASE / "data" / "product" / "model.joblib"

# words people use -> category name in the CSV
CATEGORY_WORDS = {
    "Mobile": ["mobile", "mobiles", "phone", "phones", "smartphone", "smartphones"],
    "Laptop": ["laptop", "laptops", "notebook", "notebooks"],
    "Tablet": ["tablet", "tablets", "tab", "tabs"],
    "Headphones": ["headphone", "headphones", "headset", "headsets", "earphone", "earphones"],
    "Earbuds": ["earbud", "earbuds", "buds", "earphone", "earphones", "tws"],
    "Television": ["television", "televisions", "tv", "tvs"],
    "Camera": ["camera", "cameras"],
    "Smartwatch": ["smartwatch", "smartwatches", "watch", "watches"],
    "Accessories": ["accessory", "accessories"],
    "Home Appliances": ["appliance", "appliances"],
}

# everyday words -> words used in the CSV
SYNONYMS = {
    r"\bfridges?\b": "refrigerator", r"\bair[\s-]*condition(?:er|ing)s?\b": "ac",
    r"\bmixie\b|\bmixi\b": "mixer grinder", r"\bgeyser\b": "kettle",
    r"\bpendrive\b": "pen drive", r"\bpowerbank\b": "power bank", r"\bwi[\s-]*fi\b": "wi-fi",
}

# things shoppers ask about that the CSV has no column for
NOT_IN_DATA = ["warranty", "guarantee", "delivery", "shipping", "discount", "offer", "offers", "emi",
               "rating", "ratings", "review", "reviews", "color", "colour", "return", "refund", "weight"]

STOPWORDS = set("""like want looking know details detail information info about tell something anything
got sell selling shop store option options device devices company brand purchase need needed""".split()) | set("""a an the me my i we you is are am was be to of in on at for with and or
show list give find get want need tell display search suggest recommend please can could
would do does have has any all some which what whats that this these those there product
products item items price prices priced cost costs costing rs inr rupee rupees buy good
best nice new under below above over less more than then between from upto up it its
available availability stock how many much count number average avg mean cheap cheapest
expensive costliest lowest highest low high top first sort sorted by order budget range
around about near not out who whose also only just give total one ones""".split())

NUM = r"(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?)\s*(k\b|lakhs?\b|lacs?\b|thousand\b)?"
# a number followed by one of these is a specification, not a price
NOT_UNIT = r"(?![\d.])(?!\s*(?:gb|tb|inch|mp|mah|kg|litre|ton|w\b|k video))"
MAX_OPS = r"(?:less\s+th[ae]n|lower\s+th[ae]n|cheaper\s+th[ae]n|under|below|within|up\s*to|max(?:imum)?|<=?)"
MIN_OPS = r"(?:more\s+th[ae]n|greater\s+th[ae]n|higher\s+th[ae]n|costlier\s+th[ae]n|above|over|at\s*least|min(?:imum)?|starting\s+from|>=?)"


def normalize(text: str) -> str:
    """Same clean-up for product text and questions."""
    t = str(text).lower()
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = re.sub(r"\b(?:active\s+|adaptive\s+)?noise[\s-]*cancel\w*|\banc\b", " anc ", t)
    t = re.sub(r"\b(\d+)\s+(gb|tb|inch|mp|mah|kg)\b", r"\1\2", t)
    for pattern, word in SYNONYMS.items():
        t = re.sub(pattern, word, t)
    return re.sub(r"\s+", " ", t).strip()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.\d+)?", text)


def money(value: str, suffix: str | None) -> float:
    scale = {"k": 1e3, "t": 1e3, "l": 1e5}.get((suffix or " ")[0], 1)
    return float(value) * scale



class ProductRAG:
    def __init__(self):
        self.df = None

    # ---------- training ----------
    def train(self, csv_path=CSV_PATH) -> dict:
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"discription": "description"})
        missing = {"product", "category", "description", "price", "in_stock"} - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df.dropna(subset=["product", "price"]).reset_index(drop=True)
        if df.empty:
            raise ValueError("CSV has no usable rows")
        df["in_stock"] = df["in_stock"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        df[["category", "description"]] = df[["category", "description"]].fillna("").astype(str)

        docs = [normalize(f"{r.product} {r.category} {r.description}") for r in df.itertuples()]
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.matrix = self.vectorizer.fit_transform(docs)
        self.df = df
        self.docs = [set(words(d)) for d in docs]
        self.vocab = sorted(set().union(*self.docs))
        self.categories = sorted(c for c in df["category"].unique() if c)
        self.category_words = {}
        for cat in self.categories:
            for w in {cat.lower(), *CATEGORY_WORDS.get(cat, [])}:
                self.category_words.setdefault(w, []).append(cat)
        self.brands = {words(normalize(p))[0] for p in df["product"] if words(normalize(p))} - {"anc"}
        joblib.dump(self.__dict__, MODEL_PATH)
        return self.info()

    def load(self):
        if MODEL_PATH.exists():
            self.__dict__.update(joblib.load(MODEL_PATH))
        else:
            self.train()

    def info(self) -> dict:
        return {"products": len(self.df), "categories": self.categories,
                "vocabulary": len(self.vocab), "in_stock": int(self.df["in_stock"].sum())}

    # ---------- question understanding ----------
    def fix_typos(self, q: str) -> str:
        known = set(self.vocab) | set(self.category_words) | STOPWORDS | set(NOT_IN_DATA)
        out = []
        for tok in q.split():
            core = tok.strip("?!.,")
            if core.endswith("s") and core[:-1] in self.vocab and core not in known:
                tok = core[:-1]
            elif core.isalpha() and len(core) > 3 and core not in known:
                match = get_close_matches(core, list(self.category_words) + self.vocab, n=1, cutoff=0.8)
                tok = match[0] if match else core
            out.append(tok)
        return " ".join(out)

    def parse(self, question: str) -> dict:
        q = self.fix_typos(normalize(question))
        f = {"min_price": None, "max_price": None, "in_stock": None, "categories": [],
             "brands": [], "specs": [], "sort": None, "limit": None, "intent": "search"}

        def take(pattern):
            nonlocal q
            m = re.search(pattern, q)
            if m:
                q = q[:m.start()] + " " + q[m.end():]
            return m

        if m := take(rf"\b(?:between|from)\s+{NUM}\s*(?:and|to|-)\s*{NUM}{NOT_UNIT}"):
            a, b = money(m[1], m[2] or m[4]), money(m[3], m[4])
            f["min_price"], f["max_price"] = sorted([a, b])
        if m := take(rf"(?:\bnot\s+){MIN_OPS}\s*{NUM}{NOT_UNIT}"):
            f["max_price"] = money(m[1], m[2])
        if m := take(rf"(?<![a-z]){MAX_OPS}\s*{NUM}{NOT_UNIT}"):
            f["max_price"] = money(m[1], m[2])
        if m := take(rf"(?<![a-z]){MIN_OPS}\s*{NUM}{NOT_UNIT}"):
            f["min_price"] = money(m[1], m[2])
        if m := take(rf"\b(?:around|about|near)\s+{NUM}{NOT_UNIT}"):
            v = money(m[1], m[2])
            f["min_price"], f["max_price"] = v * 0.8, v * 1.2

        if take(r"\b(?:out of stock|not available|unavailable|not in stock)\b"):
            f["in_stock"] = False
        elif take(r"\b(?:in stock|available|availability)\b"):
            f["in_stock"] = True

        if m := take(r"\btop\s+(\d+)\b|\b(\d+)\s+(?=cheapest|costliest|most expensive|best)"):
            f["limit"] = int(m[1] or m[2])

        if take(r"\b(?:how many|count|number of)\b"):
            f["intent"] = "count"
        elif take(r"\b(?:average|avg|mean)\b"):
            f["intent"] = "average"

        if take(r"\b(?:cheaper|cheapest|lowest|low to high|cheap)\b"):
            f["sort"] = "asc"
        elif take(r"\b(?:costliest|most expensive|expensive|highest|high to low|premium)\b"):
            f["sort"] = "desc"

        # "laptop stand" is an accessory, "phone with camera" is a mobile
        if re.search(r"\blaptop stand\b", q):
            f["categories"] = ["Accessories"] if "Accessories" in self.categories else []
        else:
            head = re.split(r"\b(?:with|for)\b", q)[0]
            found = [w for w in words(head) if w in self.category_words]
            found = found or [w for w in words(q) if w in self.category_words]
            for w in found:
                f["categories"] += [c for c in self.category_words[w] if c not in f["categories"]]
                q = re.sub(rf"\b{w}\b", " ", q)

        rest = [w for w in words(q) if w not in STOPWORDS]
        f["brands"] = [w for w in rest if w in self.brands]
        f["specs"] = [w for w in rest if re.fullmatch(r"\d+(?:gb|tb|inch|mp|mah|kg)", w)]
        f["terms"] = [w for w in rest if w not in f["brands"] and w not in f["specs"]]
        return f

    # ---------- general questions ----------
    def reply(self, answer: str, rows: pd.DataFrame | None = None) -> dict:
        products = [] if rows is None else rows.to_dict("records")
        return {"answer": answer, "products": products, "total": len(products), "filters": {}}

    def find_one(self, text: str):
        """Best single product for a name such as 'iphone 15'."""
        q = self.fix_typos(normalize(text))
        tokens = [w for w in words(q) if w not in STOPWORDS]
        if not tokens:
            return None
        names = [set(words(normalize(p))) for p in self.df["product"]]
        overlap = [sum(t in n for t in tokens) for n in names]
        if max(overlap) == 0:
            return None
        sim = linear_kernel(self.vectorizer.transform([" ".join(tokens)]), self.matrix)[0]
        return max(range(len(names)), key=lambda i: (overlap[i], sim[i]))

    def general(self, question: str) -> dict | None:
        q = normalize(question).strip(" ?!.")
        df = self.df
        if re.fullmatch(r"(hi+|hello|hey|help|thanks?|thank you|what can (you|i) (do|ask))( there)?", q):
            return self.reply("Hello! Ask me about price, stock, category, brand or features. For example: "
                              "'phones under 20000', 'compare iPhone 15 and Google Pixel 8a', 'is Sony Bravia available?'")
        if m := re.search(r"\b(?:compare|difference between)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+)", q) \
                or re.search(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+)", q):
            a, b = self.find_one(m[1]), self.find_one(m[2])
            if a is None or b is None or a == b:
                return self.reply("Please name two different products from the list to compare.")
            x, y = sorted([df.iloc[a], df.iloc[b]], key=lambda r: r["price"])
            diff = y["price"] - x["price"]
            gap = "Both cost the same." if diff == 0 else f"{x['product']} is ₹{diff:,.0f} cheaper than {y['product']}."
            return self.reply(gap, df.iloc[[a, b]])
        if re.search(r"\b(categories|category list|types of products|what (do|can) (you|i) (sell|buy))\b", q):
            counts = df["category"].value_counts()
            return self.reply("Categories: " + ", ".join(f"{c} ({n})" for c, n in counts.items()) + ".")
        if re.search(r"\bbrands\b", q):
            cats = [c for w in words(q) for c in self.category_words.get(w, [])]
            rows = df[df["category"].isin(cats)] if cats else df
            brands = sorted({p.split()[0] for p in rows["product"]}, key=str.lower)
            return self.reply("Brands / product lines: " + ", ".join(brands) + ".")

        asked = [w for w in NOT_IN_DATA if re.search(rf"\b{w}\b", q)]
        if asked:
            i = self.find_one(re.sub(rf"\b({'|'.join(NOT_IN_DATA)})\b", " ", q))
            answer = f"The product data has no {asked[0]} information. It only has name, category, description, price and stock."
            return self.reply(answer, None if i is None else df.iloc[[i]])
        return None

    # ---------- retrieval ----------
    def search(self, question: str) -> dict:
      
        # Walrus operator (:=)
        # := को Walrus Operator कहते हैं। इसका इस्तेमाल किसी variable में value assign करने और उसी expression में उस value को use करने के लिए होता है।
        # मान लीजिए user ने पूछा: question = "Hello" और self.general(question) यह return करता है: {"answer": "Hello! How can I help you?"} 
        # Walrus Operator इस returned value को special variable में store करेगा।
        # if check करेगा कि special में कोई truthy value है या नहीं। अगर dictionary खाली नहीं है, तो condition True होगी।
        # यह execute होगा: return special Function यहीं समाप्त हो जाएगा।
        # अगर self.general() Empty Dictionary Return करे? मान लीजिए: self.general(question) यह return करता है: {} अगली line self.parse(question) execute होगी।

        if special := self.general(question):
            return special
        f = self.parse(question)
        df = self.df
       
        mask = pd.Series(True, index=df.index)
        
        if f["categories"]:
            mask &= df["category"].isin(f["categories"])
        if f["min_price"] is not None:
            mask &= df["price"] >= f["min_price"]
        if f["max_price"] is not None:
            mask &= df["price"] <= f["max_price"]
        ask_stock = bool(re.match(r"\s*(is|are|do you have|have you got)\b", question.lower())) \
            and f["in_stock"] is True and bool(f["terms"] or f["brands"])
        if ask_stock:
            f["in_stock"] = None
        if f["in_stock"] is not None:
            mask &= df["in_stock"] == f["in_stock"]
        for word in f["specs"]:
            mask &= pd.Series([word in d for d in self.docs], index=df.index)
        if f["brands"]:  # "jbl or boat" means either one
            mask &= pd.Series([any(b in d for b in f["brands"]) for d in self.docs], index=df.index)

        text = " ".join(f["terms"] + f["brands"] + f["specs"])
        scores = linear_kernel(self.vectorizer.transform([text]), self.matrix)[0] / 2
        hits = df[mask].assign(score=scores[mask.values])

        unknown = [t for t in f["terms"] if t not in self.vocab]
        f["terms"] = [t for t in f["terms"] if t in self.vocab]
        text = " ".join(f["terms"] + f["brands"] + f["specs"])
        if unknown and not any([f["terms"], f["categories"], f["brands"], f["specs"]]):
            return self.reply(f"I have no product information about '{' '.join(unknown)}'. "
                              "Ask 'what categories do you have?' to see what is available.")

        if f["terms"]:
            # keep rows that really contain the words; fall back to similarity only
            count = pd.Series([sum(t in d for t in f["terms"]) for d in self.docs], index=df.index)[hits.index]
            hits = hits[(count == count.max()) & (count > 0)]

        has_condition = any([f["categories"], f["brands"], f["specs"], f["terms"], f["sort"], f["in_stock"] is not None,
                             f["min_price"] is not None, f["max_price"] is not None, f["intent"] != "search"])
        if not has_condition:
            hits = hits.iloc[0:0]

        if f["sort"] or f["min_price"] is not None or f["max_price"] is not None:
            hits = hits.sort_values("price", ascending=f["sort"] != "desc")
        else:
            hits = hits.sort_values("score", ascending=False, kind="stable")

        single = f["sort"] and re.search(r"\b(cheaper|cheapest|costliest|most expensive)\b", question.lower()) \
            and not re.search(r"\b(products|items|mobiles|phones|laptops|tablets|tvs|cameras|watches|headphones|earbuds)\b", question.lower())
        limit = f["limit"] or (1 if single else None)
        if limit:
            hits = hits.head(limit)

        products = hits.drop(columns="score").to_dict("records")
        answer = self.answer(f, hits, has_condition)
        if unknown:
            answer += f" (The data says nothing about '{' '.join(unknown)}', so I ignored it.)"
        return {"answer": answer, "products": products,
                "total": len(products), "filters": {k: v for k, v in f.items() if v not in (None, [], "search")}}

    def answer(self, f: dict, hits: pd.DataFrame, has_condition: bool) -> str:
        if not has_condition:
            return "I can answer questions about the products. Try: 'show products less than 5000'."
        cond = []
        if f["categories"]:
            cond.append("in " + " / ".join(f["categories"]))
        if f["brands"]:
            cond.append("from " + ", ".join(b.title() for b in f["brands"]))
        if f["specs"] or f["terms"]:
            cond.append("matching '" + " ".join(f["specs"] + f["terms"]) + "'")
        lo, hi = f["min_price"], f["max_price"]
        if lo is not None and hi is not None:
            cond.append(f"priced ₹{lo:,.0f} to ₹{hi:,.0f}")
        elif hi is not None:
            cond.append(f"priced up to ₹{hi:,.0f}")
        elif lo is not None:
            cond.append(f"priced from ₹{lo:,.0f}")
        if f["in_stock"] is not None:
            cond.append("in stock" if f["in_stock"] else "out of stock")
        text = " ".join(cond)

        if hits.empty:
            return f"No products found {text}.".replace(" .", ".")
        if f["intent"] == "count":
            return f"There are {len(hits)} products {text}.".replace(" .", ".")
        if f["intent"] == "average":
            return f"The average price of {len(hits)} products {text} is ₹{hits['price'].mean():,.0f}.".replace("  ", " ")
        if len(hits) == 1:
            r = hits.iloc[0]
            stock = "in stock" if r["in_stock"] else "out of stock"
            return f"{r['product']} costs ₹{r['price']:,.0f} and is {stock}. {r['description']}."
        return f"I found {len(hits)} products {text}.".replace(" .", ".")
