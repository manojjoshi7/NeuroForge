# 🧠 NeuroForge

**NeuroForge** is a modern, interactive Machine Learning platform built using **FastAPI**, **Scikit-Learn**, and **React.js**. It allows users to train, test, and visualize Supervised, Unsupervised, and Reinforcement Learning algorithms all in one place.

---

## ✨ Key Features

*   **Supervised Learning:** Train and evaluate Classification and Regression models (e.g., Linear Regression, Random Forest, SVM).
*   **Unsupervised Learning:** Discover hidden data patterns using Clustering and Dimensionality Reduction techniques (e.g., K-Means, PCA).
*   **Reinforcement Learning:** Interactive environment to train and simulate agent-based learning models.
*   **Real-Time Predictions:** High-speed API responses and live model inference powered by FastAPI.
*   **Interactive UI:** A responsive React.js dashboard featuring dynamic charts and evaluation metrics for easy result analysis.

---

## 🛠️ Tech Stack

*   **Frontend:** React.js,*
*   **Backend:** FastAPI, Python, Uvicorn
*   **Machine Learning:** Scikit-Learn, NumPy, Pandas, Gymnasium *(for RL)*

---

## 📂 Project Structure

```text
NeuroForge/
├── backend/                # FastAPI and ML models source code
│   ├── app/
│   │   ├── ml/         # Supervised, Unsupervised, and RL scripts
│   │   |-- static
│   │   └── main.py         # FastAPI entry point
│   └── requirements.txt    # Python dependencies
├── frontend/               # React.js application
│   ├── src/
│   │   ├── components/     # Reusable UI components
│   │   └── App.js
│   └── package.json        # Node dependencies
└── README.md
```

---

## 🚀 Installation & Setup

Follow these steps to run the project locally on your machine:

### 1. Clone the Repository
```bash
git clone https://github.com
cd NeuroForge
```

### 2. Backend Setup (FastAPI + Scikit-Learn)
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
The backend server will start at `http://127.0.0.1:8000`. Visit `http://127.0.0` to view the interactive API documentation.

### 3. Frontend Setup (React.js)
Open a new terminal window and navigate to the frontend directory:
```bash
cd frontend
npm install
npm start
```
The frontend application will open at `http://localhost:3000`.

