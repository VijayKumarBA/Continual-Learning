# 🧠 NeuralDecide — Continual Learning AI System
### Personalized Decision Making with Forgetting Control (EWC + Memory Replay)

---

## 📂 Project Structure

```
project/
│
├── colab_notebook.ipynb        ← Full training notebook (run in Google Colab)
│
├── backend/
│   └── app.py                  ← Flask API server
│
├── frontend/
│   ├── index.html              ← Prediction + input form page
│   ├── dashboard.html          ← Metrics & history dashboard
│   ├── style.css               ← Full design system
│   ├── app.js                  ← Prediction page logic
│   └── dashboard.js            ← Dashboard charts & data
│
├── model/                      ← Model files go here (after Colab)
│   ├── personalization_model.pt   ← EWC-trained model (download from Colab)
│   └── metrics.json               ← Training metrics (download from Colab)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (3 Steps)

### Step 1 — Train the Model (Google Colab)
### Step 2 — Download Model Files
### Step 3 — Run the Web App Locally

---

## 📦 PART 1: Google Colab Training

### 1.1 Open Colab
1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload `colab_notebook.ipynb` → File → Upload Notebook
3. **Runtime → Change runtime type → T4 GPU** (optional but faster)
4. Run all cells top to bottom (`Runtime → Run All`)

### 1.2 What Happens During Training

| Phase | Description |
|-------|-------------|
| Dataset Gen | 3 synthetic tasks: Movies, Food, Courses (2000 samples each) |
| Model Init | 4-layer MLP: 20 → 128 → 256 → 128 → 64 → 3 |
| Exp 1 | Train WITHOUT EWC → measure catastrophic forgetting |
| Exp 2 | Train WITH EWC + Memory Replay → measure forgetting control |
| Fisher Info | Compute diagonal FIM after each task |
| Plots | Accuracy matrix, forgetting chart, comparison bars |
| Export | `model/personalization_model.pt` + `model/metrics.json` |

### 1.3 Training Time
- ~3–8 minutes on Colab GPU
- ~15–25 minutes on Colab CPU

### 1.4 Download Model from Colab
The last cell automatically downloads `model_package.zip` containing:
- `model/personalization_model.pt`  
- `model/metrics.json`  
- `continual_learning_results.png`

**Manual download** (if needed):
```python
from google.colab import files
files.download('model/personalization_model.pt')
files.download('model/metrics.json')
```

---

## 💻 PART 2: Run Web App Locally

### 2.1 Prerequisites
- Python 3.9+ installed
- `pip` available

### 2.2 Setup

```bash
# 1. Clone / download this project
cd project/

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Copy model files (after downloading from Colab)
#    Unzip model_package.zip and copy:
cp /path/to/personalization_model.pt model/
cp /path/to/metrics.json model/

# 4. Start Flask
cd backend/
python app.py
```

### 2.3 Open the App
```
http://localhost:5000         ← Prediction page
http://localhost:5000/dashboard.html  ← Dashboard
```

---

## 🔌 API Reference

### `GET /api/status`
Check server + model status.

**Response:**
```json
{
  "status": "online",
  "model_loaded": true,
  "tasks": { "1": {...}, "2": {...}, "3": {...} },
  "timestamp": "2024-01-15T10:30:00"
}
```

---

### `POST /api/predict`
Get a personalized recommendation.

**Request Body:**
```json
{
  "task_id": "1",
  "user_profile": {
    "age": 28,
    "income_level": 65,
    "time_available": 2,
    "social_score": 70,
    "adventure_score": 80,
    "health_score": 45,
    "tech_affinity": 85,
    "budget": 60,
    "past_ratings_avg": 4.2,
    "session_length": 45,
    "device_type": 1,
    "location_urban": 1,
    "weekend": 0,
    "evening": 1,
    "prev_category_0": 50,
    "prev_category_1": 50,
    "prev_category_2": 50,
    "engagement_rate": 72,
    "feedback_positivity": 65,
    "loyalty_score": 55
  }
}
```

**Response:**
```json
{
  "mode": "model",
  "task": "Movie Recommendation",
  "task_id": "1",
  "top_recommendation": "Action",
  "confidence": 72.3,
  "all_probabilities": [
    {"class": "Action",  "probability": 72.3, "emoji": "🎬", "description": "..."},
    {"class": "Drama",   "probability": 17.1, "emoji": "🎭", "description": "..."},
    {"class": "Comedy",  "probability": 10.6, "emoji": "😂", "description": "..."}
  ],
  "session_id": "a3f7b2",
  "timestamp": "2024-01-15T10:30:00"
}
```

---

### `POST /api/feedback`
Submit rating + actual choice.

**Request Body:**
```json
{
  "session_id": "a3f7b2",
  "task_id": "1",
  "recommendation": "Action",
  "rating": 4,
  "actual_choice": "Action"
}
```

**Response:**
```json
{
  "status": "recorded",
  "feedback_id": "b1c2d3",
  "prediction_correct": true,
  "message": "✅ Thanks! Your feedback improves future recommendations.",
  "total_feedback_count": 12
}
```

---

### `GET /api/history?task_id=1&limit=20`
Fetch prediction history.

### `GET /api/metrics`
Fetch training + live metrics (used by dashboard).

### `POST /api/update-user`
Trigger user profile adaptation.

---

## 🧠 Architecture Deep Dive

### Neural Network
```
Input (20 features)
    ↓
FC(128) → BatchNorm → ReLU → Dropout(0.3)
    ↓
FC(256) → BatchNorm → ReLU → Dropout(0.3)
    ↓
FC(128) → BatchNorm → ReLU → Dropout(0.3)
    ↓
FC(64)  → BatchNorm → ReLU → Dropout(0.3)
    ↓
FC(3) → Softmax → Class Probabilities
```

### EWC Loss Function
```
L_total = L_task(θ) + λ/2 · Σᵢ Fᵢ · (θᵢ − θ*ᵢ)²

Where:
  L_task  = CrossEntropy loss on current task
  Fᵢ      = Fisher Information diagonal (importance of weight i)
  θ*ᵢ     = optimal weights after previous task
  λ       = EWC strength (8000 in this implementation)
```

### Memory Replay
- 200 samples/task stored with stratified class sampling
- Rehearsal at each training step: 32 sample mixed batch
- Replay contribution: 30% of total loss

### Forgetting Metric
```
Forgetting(task_t) = max_{k=t..T-1} A(k,t) - A(T,t)

Where A(i,t) = accuracy on task t after training task i
```

---

## 📊 Expected Results

| Metric | No EWC | With EWC + Replay |
|--------|--------|-------------------|
| Avg Accuracy | ~55–65% | ~70–82% |
| Forgetting Rate | ~25–40% | ~5–15% |
| Task 1 after Task 3 | Low | High |
| Task 2 after Task 3 | Low | Moderate–High |

---

## 📋 Example Inputs & Outputs

### Young Tech User (Task 3 — Courses)
```json
Input: { age: 22, tech_affinity: 95, adventure_score: 80, income_level: 40 }
Output: Tech (85.2% confidence) → "Cutting-edge AI, programming courses"
```

### Health-Conscious Professional (Task 2 — Food)
```json
Input: { health_score: 90, income_level: 75, budget: 70, social_score: 60 }
Output: Healthy (78.4% confidence) → "Nutritious energizing meal options"
```

### Weekend Movie Fan (Task 1 — Movies)
```json
Input: { weekend: true, social_score: 85, adventure_score: 30, evening: true }
Output: Comedy (71.1% confidence) → "Light-hearted fun entertainment"
```

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `Model not found` | Copy `.pt` and `.json` files to `project/model/` |
| `flask not found` | Run `pip install flask flask-cors` |
| `torch not found` | Run `pip install torch` (CPU version is fine) |
| App shows Demo Mode | Model files missing, but app still works with random predictions |
| Port 5000 busy | Edit `app.py` → `port=5001` and update frontend `API` URL |
| Colab download fails | Re-run last cell, or manually use `files.download()` |

---

## 🔬 Continual Learning Theory

**Catastrophic Forgetting**: Neural networks trained sequentially on multiple tasks tend to lose accuracy on earlier tasks when trained on new ones. Weight plasticity needed for new learning destroys old memories.

**Elastic Weight Consolidation (Kirkpatrick et al., 2017)**: Identifies which weights are *important* to past tasks using the Fisher Information Matrix (diagonal approximation of the Hessian). During new task training, a quadratic penalty prevents large changes to important weights — like elastic bands keeping weights close to their optimal values.

**Memory Replay (Complementary Learning Systems)**: Stores a small episodic buffer of past task examples. Interleaving past examples with new training mimics hippocampal replay during sleep, preventing the neocortex from overwriting old memories.

---

## ⚙️ Running Without Colab Model (Demo Mode)

The web app runs in **Demo Mode** if no model is present:
- Predictions use weighted random sampling
- All UI features work (feedback, history, dashboard)
- Useful for testing the UI before training

---

*Built with PyTorch · Flask · Vanilla JS · EWC Continual Learning*
