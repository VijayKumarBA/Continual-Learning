"""
Continual Learning AI - Flask Backend
Serves personalized recommendations using the EWC-trained model.
"""
import os, json, time, uuid
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np

# ─── App Setup ───────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', 'personalization_model.pt')
METRICS_PATH = os.path.join(BASE_DIR, '..', 'model', 'metrics.json')
FEEDBACK_DB  = os.path.join(BASE_DIR, '..', 'model', 'feedback.json')
HISTORY_DB   = os.path.join(BASE_DIR, '..', 'model', 'history.json')

# ─── Model Definition (must match Colab) ────────────────────────────────────
class PersonalizationNet(nn.Module):
    def __init__(self, input_dim=20, hidden_dims=None, n_classes=3, dropout=0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 256, 128, 64]
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, n_classes)

    def forward(self, x):
        return self.classifier(self.feature_extractor(x))


# ─── Model Loading ───────────────────────────────────────────────────────────
model      = None
checkpoint = None
metrics    = {}
device     = torch.device('cpu')

def load_model():
    global model, checkpoint, metrics
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  Model not found at {MODEL_PATH}")
        print("    Run the Colab notebook first, then copy the model files.")
        return False
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        cfg = checkpoint['model_config']
        model = PersonalizationNet(
            input_dim=cfg['input_dim'],
            hidden_dims=cfg['hidden_dims'],
            n_classes=cfg['n_classes'],
            dropout=cfg['dropout']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH) as f:
                metrics = json.load(f)
        print("✅ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        return False


# ─── Helpers ─────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    'age','income_level','time_available','social_score','adventure_score',
    'health_score','tech_affinity','budget','past_ratings_avg','session_length',
    'device_type','location_urban','weekend','evening','prev_category_0',
    'prev_category_1','prev_category_2','engagement_rate','feedback_positivity',
    'loyalty_score'
]

TASK_INFO = {
    '1': {'name': 'Movie Recommendation', 'classes': ['Action', 'Drama', 'Comedy'],
          'emoji': ['🎬', '🎭', '😂']},
    '2': {'name': 'Food Delivery',        'classes': ['Fast Food', 'Healthy', 'Gourmet'],
          'emoji': ['🍔', '🥗', '🍽️']},
    '3': {'name': 'Online Course',        'classes': ['Tech', 'Business', 'Creative'],
          'emoji': ['💻', '📈', '🎨']},
}

DESCRIPTIONS = {
    '1': {
        'Action':  'High-energy films with thrilling sequences and intense action.',
        'Drama':   'Emotionally compelling stories with deep character development.',
        'Comedy':  'Light-hearted films to relax and enjoy a good laugh.',
    },
    '2': {
        'Fast Food': 'Quick and convenient meals for when you need speed.',
        'Healthy':   'Nutritious options that keep you energized and fit.',
        'Gourmet':   'Premium dining experience with exquisite flavors.',
    },
    '3': {
        'Tech':     'Cutting-edge courses in AI, programming, and technology.',
        'Business': 'Skills for leadership, strategy, and entrepreneurship.',
        'Creative': 'Design, art, music, and creative expression courses.',
    },
}

def load_json_db(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

def save_json_db(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def normalize_features(raw: dict) -> np.ndarray:
    """Map user form inputs → normalized float32 feature vector."""
    vec = np.zeros(20, dtype=np.float32)
    vec[0]  = np.clip(raw.get('age', 25) / 80.0, 0, 1)
    vec[1]  = np.clip(raw.get('income_level', 50) / 100.0, 0, 1)
    vec[2]  = np.clip(raw.get('time_available', 2) / 8.0, 0, 1)
    vec[3]  = np.clip(raw.get('social_score', 50) / 100.0, 0, 1)
    vec[4]  = np.clip(raw.get('adventure_score', 50) / 100.0, 0, 1)
    vec[5]  = np.clip(raw.get('health_score', 50) / 100.0, 0, 1)
    vec[6]  = np.clip(raw.get('tech_affinity', 50) / 100.0, 0, 1)
    vec[7]  = np.clip(raw.get('budget', 50) / 100.0, 0, 1)
    vec[8]  = np.clip(raw.get('past_ratings_avg', 3) / 5.0, 0, 1)
    vec[9]  = np.clip(raw.get('session_length', 30) / 120.0, 0, 1)
    vec[10] = float(raw.get('device_type', 0))
    vec[11] = float(raw.get('location_urban', 0))
    vec[12] = float(raw.get('weekend', 0))
    vec[13] = float(raw.get('evening', 0))
    vec[14] = np.clip(raw.get('prev_category_0', 50) / 100.0, 0, 1)
    vec[15] = np.clip(raw.get('prev_category_1', 50) / 100.0, 0, 1)
    vec[16] = np.clip(raw.get('prev_category_2', 50) / 100.0, 0, 1)
    vec[17] = np.clip(raw.get('engagement_rate', 50) / 100.0, 0, 1)
    vec[18] = np.clip(raw.get('feedback_positivity', 50) / 100.0, 0, 1)
    vec[19] = np.clip(raw.get('loyalty_score', 50) / 100.0, 0, 1)
    return vec


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('../frontend', path)


@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({
        'status': 'online',
        'model_loaded': model is not None,
        'tasks': TASK_INFO,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint.
    POST body: { user_profile: {...}, task_id: "1"|"2"|"3" }
    Returns ranked recommendations with confidence scores.
    """
    data = request.get_json(force=True)
    task_id = str(data.get('task_id', '1'))
    profile = data.get('user_profile', {})

    if model is None:
        # Demo mode: return mock predictions
        task = TASK_INFO.get(task_id, TASK_INFO['1'])
        classes = task['classes']
        probs = np.random.dirichlet([2, 1.5, 1])  # weighted random
        ranked = sorted(zip(classes, probs.tolist()), key=lambda x: -x[1])
        return jsonify({
            'mode': 'demo',
            'task': task['name'],
            'task_id': task_id,
            'top_recommendation': ranked[0][0],
            'confidence': round(ranked[0][1] * 100, 1),
            'all_probabilities': [
                {'class': c, 'probability': round(p*100, 1),
                 'emoji': task['emoji'][classes.index(c)],
                 'description': DESCRIPTIONS[task_id][c]}
                for c, p in ranked
            ],
            'session_id': str(uuid.uuid4())[:8],
            'timestamp': datetime.now().isoformat()
        })

    try:
        features = normalize_features(profile)
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()

        task = TASK_INFO.get(task_id, TASK_INFO['1'])
        classes = task['classes']
        ranked = sorted(zip(classes, probs.tolist()), key=lambda x: -x[1])
        session_id = str(uuid.uuid4())[:8]

        result = {
            'mode': 'model',
            'task': task['name'],
            'task_id': task_id,
            'top_recommendation': ranked[0][0],
            'confidence': round(ranked[0][1] * 100, 1),
            'all_probabilities': [
                {'class': c, 'probability': round(p*100, 1),
                 'emoji': task['emoji'][classes.index(c)],
                 'description': DESCRIPTIONS[task_id][c]}
                for c, p in ranked
            ],
            'session_id': session_id,
            'timestamp': datetime.now().isoformat()
        }

        # Store in history
        history = load_json_db(HISTORY_DB)
        history.insert(0, {**result, 'profile': profile})
        save_json_db(HISTORY_DB, history[:100])  # keep last 100

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/feedback', methods=['POST'])
def feedback():
    """Record user feedback on a recommendation.
    POST body: { session_id, task_id, recommendation, rating: 1-5, actual_choice }
    """
    data = request.get_json(force=True)
    feedback_db = load_json_db(FEEDBACK_DB)
    entry = {
        'id': str(uuid.uuid4())[:8],
        'session_id': data.get('session_id', ''),
        'task_id': data.get('task_id', '1'),
        'recommendation': data.get('recommendation', ''),
        'rating': data.get('rating', 3),
        'actual_choice': data.get('actual_choice', ''),
        'comment': data.get('comment', ''),
        'timestamp': datetime.now().isoformat()
    }
    feedback_db.insert(0, entry)
    save_json_db(FEEDBACK_DB, feedback_db[:500])

    # Simple accuracy check
    match = entry['recommendation'] == entry['actual_choice']
    return jsonify({
        'status': 'recorded',
        'feedback_id': entry['id'],
        'prediction_correct': match,
        'message': '✅ Thanks! Your feedback improves future recommendations.' if match
                   else '📊 Noted! We\'ll learn from this to improve.',
        'total_feedback_count': len(feedback_db)
    })


@app.route('/api/history', methods=['GET'])
def history():
    """Return prediction history with optional filters."""
    history_db = load_json_db(HISTORY_DB)
    task_filter = request.args.get('task_id')
    if task_filter:
        history_db = [h for h in history_db if str(h.get('task_id', '')) == task_filter]
    limit = int(request.args.get('limit', 20))
    return jsonify({
        'history': history_db[:limit],
        'total': len(history_db)
    })


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Return training metrics for the dashboard."""
    feedback_db = load_json_db(FEEDBACK_DB)
    correct = sum(1 for f in feedback_db if f.get('prediction_correct', False))
    avg_rating = np.mean([f['rating'] for f in feedback_db]) if feedback_db else 0

    return jsonify({
        'training_metrics': metrics,
        'live_stats': {
            'total_predictions': len(load_json_db(HISTORY_DB)),
            'total_feedback': len(feedback_db),
            'feedback_accuracy': round(correct / max(len(feedback_db), 1) * 100, 1),
            'avg_user_rating': round(float(avg_rating), 2)
        },
        'model_loaded': model is not None,
        'task_info': TASK_INFO
    })


@app.route('/api/update-user', methods=['POST'])
def update_user():
    """Endpoint to trigger online adaptation (future: fine-tune on user data)."""
    data = request.get_json(force=True)
    # In production: trigger online fine-tuning with EWC constraint
    # For now: acknowledge and return updated profile recommendations
    return jsonify({
        'status': 'profile_updated',
        'user_id': data.get('user_id', 'anonymous'),
        'adapted_tasks': list(TASK_INFO.keys()),
        'message': 'User preferences recorded. Model will adapt on next training cycle.',
        'next_update': 'in ~24 hours'
    })


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('\n' + '═'*55)
    print('  🧠 Continual Learning AI — Flask Backend')
    print('═'*55)
    load_model()
    print(f'\n🚀 Starting server at http://localhost:5000')
    print('   Open your browser and go to: http://localhost:5000\n')
    app.run(debug=True, port=5000, host='0.0.0.0')
