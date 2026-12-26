"""
q_learning.py
-------------
Feedback (👍 / 👎) से सीखने वाला Q-Learning सिस्टम।

Idea:
  State  = Customer के Question का प्रकार (जैसे refund, delivery, account ...)
  Action = TF-IDF से मिले Top-K Chunks में से कोई एक Chunk
  Reward = 👍 → +1,  👎 → -1

Update Rule (हर Question एक अलग Episode है, अगला State नहीं होता,
इसलिए gamma * max Q(s') वाला हिस्सा 0 है):

    Q(s, a) ← Q(s, a) + α · (reward − Q(s, a))

यह NLP Model को दोबारा Train नहीं करता। यह सिर्फ़ यह सीखता है कि किस प्रकार
के Query में कौन-सा Chunk ज़्यादा उपयोगी रहा।
"""

import json
import random
from pathlib import Path

# State पहचानने के लिए Keywords (English + Hindi)। अपने Business के हिसाब से बदलें।
QUERY_TYPES: dict[str, list[str]] = {
    "refund_return": ["refund", "return", "money back", "cancel", "cancellation", "रिफंड", "वापसी", "पैसे वापस", "रद्द"],
    "delivery_shipping": ["delivery", "shipping", "ship", "track", "tracking", "courier", "डिलीवरी", "शिपिंग", "ट्रैक"],
    "payment_billing": ["payment", "pay", "invoice", "bill", "billing", "charge", "upi", "card", "पेमेंट", "भुगतान", "बिल"],
    "account_login": ["account", "login", "password", "otp", "sign in", "register", "अकाउंट", "पासवर्ड", "लॉगिन"],
    "warranty_repair": ["warranty", "repair", "replace", "replacement", "defect", "वारंटी", "मरम्मत", "बदल"],
    "pricing_plans": ["price", "pricing", "cost", "plan", "discount", "offer", "कीमत", "मूल्य", "प्लान", "छूट"],
    "contact_support": ["contact", "support", "phone", "email", "helpline", "hours", "संपर्क", "सहायता", "समय"],
}
DEFAULT_STATE = "general"


def detect_state(query: str) -> str:
    """Query में कौन-से Keywords हैं, उसके आधार पर State चुनता है।"""
    q = query.lower()
    best_state, best_hits = DEFAULT_STATE, 0
    for state, words in QUERY_TYPES.items():
        hits = sum(1 for w in words if w in q)
        if hits > best_hits:
            best_state, best_hits = state, hits
    return best_state


class QLearningSelector:
    def __init__(
        self,
        path: str       = "data/q_table.json",
        alpha: float    = 0.5,
        epsilon: float  = 0.1,
        q_weight: float = 0.3,
    ):
        self.path       = Path(path)
        self.alpha      = alpha          # Learning rate
        self.epsilon    = epsilon        # कितनी बार नया Chunk आज़माना है (Exploration)
        self.q_weight   = q_weight       # Final score में Q-value का वज़न
        self.q_table: dict[str, dict[str, float]] = {}
        self.visits: dict[str, dict[str, int]] = {}
        self.load()

    # ---------- Q-value ----------
    def q(self, state: str, chunk_id: str) -> float:
        return self.q_table.get(state, {}).get(chunk_id, 0.0)

    # ---------- Action चुनना ----------
    def choose(
        self,
        state: str,
        candidates: list[tuple[str, float]],
        exclude: set[str] | None = None,
        explore: bool = True,
    ) -> tuple[str, float, str] | None:
        """
        candidates: [(chunk_id, tfidf_similarity), ...]
        return: (chunk_id, similarity, mode) जहाँ mode = "explore" या "exploit"
        """
        exclude = exclude or set()
        pool = [(cid, sim) for cid, sim in candidates if cid not in exclude]
        if not pool:
            return None

        # Epsilon-greedy: कभी-कभी कोई भी Candidate आज़माओ
        if explore and len(pool) > 1 and random.random() < self.epsilon:
            cid, sim = random.choice(pool)
            return cid, sim, "explore"

        # Exploit: similarity + q_weight * Q सबसे ज़्यादा वाला Chunk
        cid, sim = max(pool, key=lambda x: x[1] + self.q_weight * self.q(state, x[0]))
        return cid, sim, "exploit"

    # ---------- Feedback से सीखना ----------
    def update(self, state: str, chunk_id: str, reward: float) -> float:
        old = self.q(state, chunk_id)
        new = old + self.alpha * (reward - old)
        self.q_table.setdefault(state, {})[chunk_id] = round(new, 4)
        self.visits.setdefault(state, {})
        self.visits[state][chunk_id] = self.visits[state].get(chunk_id, 0) + 1
        self.save()
        return new

    # ---------- Save / Load ----------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"q_table": self.q_table, "visits": self.visits}, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.q_table = data.get("q_table", {})
            self.visits = data.get("visits", {})

    def reset(self) -> None:
        self.q_table, self.visits = {}, {}
        self.save()
