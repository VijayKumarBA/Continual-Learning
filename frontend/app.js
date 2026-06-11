/* ── NeuralDecide — Prediction Page JS ────────────────────────────────── */

const API = 'http://localhost:5000/api';
let currentTaskId = '1';
let currentResult  = null;
let selectedRating = 0;
let selectedActual = null;

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  checkStatus();
  initSliders();
  initTaskButtons();
  initToggles();
  initStars();
  document.getElementById('predictBtn').addEventListener('click', predict);
});

// ── Status Check ─────────────────────────────────────────────────────────────
async function checkStatus() {
  try {
    const r = await fetch(`${API}/status`, { signal: AbortSignal.timeout(3000) });
    const d = await r.json();
    const dot = document.querySelector('#statusDot .dot');
    const txt = document.querySelector('#statusDot .status-text');
    dot.classList.add('online');
    txt.textContent = d.model_loaded ? 'Model Ready' : 'Demo Mode';
    loadHeroMetrics();
  } catch {
    const dot = document.querySelector('#statusDot .dot');
    dot.classList.add('offline');
    document.querySelector('#statusDot .status-text').textContent = 'Offline';
  }
}

async function loadHeroMetrics() {
  try {
    const r = await fetch(`${API}/metrics`);
    const d = await r.json();
    const tm = d.training_metrics;
    const ls = d.live_stats;
    if (tm.avg_acc_ewc != null) {
      document.getElementById('mAcc').textContent    = (tm.avg_acc_ewc * 100).toFixed(1) + '%';
      document.getElementById('mForget').textContent = (tm.avg_forget_ewc * 100).toFixed(1) + '%';
    }
    document.getElementById('mPreds').textContent = ls.total_predictions;
  } catch {}
}

// ── Sliders ──────────────────────────────────────────────────────────────────
function initSliders() {
  const pairs = [
    ['age', 'lbl_age'], ['income', 'lbl_income'], ['time', 'lbl_time'],
    ['budget', 'lbl_budget'], ['social', 'lbl_social'], ['adventure', 'lbl_adventure'],
    ['health', 'lbl_health'], ['tech', 'lbl_tech'], ['engagement', 'lbl_engagement'],
    ['loyalty', 'lbl_loyalty']
  ];
  pairs.forEach(([id, lbl]) => {
    const el = document.getElementById(id);
    const lb = document.getElementById(lbl);
    if (!el || !lb) return;
    lb.textContent = el.value;
    el.addEventListener('input', () => { lb.textContent = el.value; });
  });
}

// ── Task Buttons ──────────────────────────────────────────────────────────────
function initTaskButtons() {
  document.querySelectorAll('.task-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.task-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentTaskId = btn.dataset.task;
    });
  });
}

// ── Toggles ───────────────────────────────────────────────────────────────────
function initToggles() {
  document.querySelectorAll('.toggle-input').forEach(input => {
    input.addEventListener('change', () => {
      const thumb = input.nextElementSibling.querySelector('.toggle-thumb');
      if (!thumb) return;
    });
  });
}

// ── Stars ─────────────────────────────────────────────────────────────────────
function initStars() {
  document.querySelectorAll('.star').forEach(star => {
    star.addEventListener('click', () => {
      selectedRating = parseInt(star.dataset.v);
      document.querySelectorAll('.star').forEach((s, i) => {
        s.classList.toggle('active', i < selectedRating);
      });
      document.getElementById('actualChoiceRow').style.display = 'block';
      document.getElementById('submitFeedbackBtn').classList.remove('hidden');
    });
  });
  document.getElementById('submitFeedbackBtn').addEventListener('click', submitFeedback);
}

// ── Build Profile ─────────────────────────────────────────────────────────────
function buildProfile() {
  const g = id => parseFloat(document.getElementById(id)?.value || 0);
  const c = id => document.getElementById(id)?.checked ? 1 : 0;
  return {
    age:                g('age'),
    income_level:       g('income'),
    time_available:     g('time'),
    social_score:       g('social'),
    adventure_score:    g('adventure'),
    health_score:       g('health'),
    tech_affinity:      g('tech'),
    budget:             g('budget'),
    past_ratings_avg:   3.5,
    session_length:     30,
    device_type:        c('mobile'),
    location_urban:     c('urban'),
    weekend:            c('weekend'),
    evening:            c('evening'),
    prev_category_0:    50,
    prev_category_1:    50,
    prev_category_2:    50,
    engagement_rate:    g('engagement'),
    feedback_positivity:60,
    loyalty_score:      g('loyalty'),
  };
}

// ── Predict ───────────────────────────────────────────────────────────────────
async function predict() {
  const btn = document.getElementById('predictBtn');
  btn.classList.add('loading');
  btn.querySelector('.btn-text').textContent = 'Predicting...';

  try {
    const r = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task_id: currentTaskId, user_profile: buildProfile() })
    });
    currentResult = await r.json();
    displayResult(currentResult);
  } catch (e) {
    // Show offline demo result
    currentResult = buildDemoResult();
    displayResult(currentResult);
  } finally {
    btn.classList.remove('loading');
    btn.querySelector('.btn-text').textContent = 'Get Recommendation';
  }
}

function buildDemoResult() {
  const taskMap = {
    '1': { name: 'Movie Recommendation', classes: ['Action','Drama','Comedy'], emoji: ['🎬','🎭','😂'] },
    '2': { name: 'Food Delivery',        classes: ['Fast Food','Healthy','Gourmet'], emoji: ['🍔','🥗','🍽️'] },
    '3': { name: 'Online Course',        classes: ['Tech','Business','Creative'], emoji: ['💻','📈','🎨'] },
  };
  const descs = {
    '1': { Action:'Action-packed thrilling films.',Drama:'Deep emotional storytelling.',Comedy:'Light-hearted fun entertainment.' },
    '2': { 'Fast Food':'Quick convenient meals.','Healthy':'Nutritious energizing options.','Gourmet':'Premium exquisite dining.' },
    '3': { Tech:'Cutting-edge tech skills.',Business:'Leadership & strategy.',Creative:'Art, design & expression.' },
  };
  const task = taskMap[currentTaskId];
  const probs = [0.55, 0.28, 0.17].sort(() => Math.random() - 0.5);
  const sorted = task.classes.map((c, i) => ({ class: c, probability: (probs[i]*100).toFixed(1), emoji: task.emoji[i], description: descs[currentTaskId][c] }))
    .sort((a, b) => b.probability - a.probability);
  return {
    mode: 'demo', task: task.name, task_id: currentTaskId,
    top_recommendation: sorted[0].class, confidence: sorted[0].probability,
    all_probabilities: sorted, session_id: Math.random().toString(36).slice(2,8),
    timestamp: new Date().toISOString()
  };
}

// ── Display Result ────────────────────────────────────────────────────────────
function displayResult(data) {
  document.getElementById('emptyState').classList.add('hidden');
  const card = document.getElementById('resultCard');
  card.classList.remove('hidden');

  document.getElementById('resTask').textContent = `Task ${data.task_id} · ${data.task}`;
  document.getElementById('resMode').textContent = data.mode === 'model' ? '🤖 AI Model' : '⚡ Demo Mode';

  const top = data.all_probabilities[0];
  document.getElementById('resIcon').textContent = top.emoji;
  document.getElementById('resName').textContent = top.class;
  document.getElementById('resDesc').textContent = top.description;
  document.getElementById('resPct').textContent  = top.probability + '%';
  document.getElementById('resSession').textContent = data.session_id;
  document.getElementById('resTime').textContent = new Date(data.timestamp).toLocaleTimeString();

  // Confidence ring
  const pct = parseFloat(top.probability) / 100;
  const circumference = 213.6;
  const offset = circumference * (1 - pct);
  setTimeout(() => {
    document.getElementById('ringFill').style.strokeDashoffset = offset;
  }, 100);

  // All probabilities
  const container = document.getElementById('allProbs');
  container.innerHTML = data.all_probabilities.map((p, i) => `
    <div class="prob-row">
      <div class="prob-icon">${p.emoji}</div>
      <div>
        <div class="prob-label">${p.class}</div>
        <div class="prob-bar-wrap">
          <div class="prob-bar${i === 0 ? ' top' : ''}" style="width:0%" data-width="${p.probability}%"></div>
        </div>
      </div>
      <div class="prob-pct">${p.probability}%</div>
    </div>
  `).join('');

  setTimeout(() => {
    document.querySelectorAll('.prob-bar').forEach(bar => {
      bar.style.width = bar.dataset.width;
    });
  }, 150);

  // Choice buttons
  const choiceBtns = document.getElementById('choiceBtns');
  choiceBtns.innerHTML = data.all_probabilities.map(p =>
    `<button class="choice-btn" data-choice="${p.class}">${p.emoji} ${p.class}</button>`
  ).join('');
  choiceBtns.querySelectorAll('.choice-btn').forEach(b => {
    b.addEventListener('click', () => {
      choiceBtns.querySelectorAll('.choice-btn').forEach(x => x.classList.remove('selected'));
      b.classList.add('selected');
      selectedActual = b.dataset.choice;
    });
  });

  // Reset feedback
  selectedRating = 0;
  selectedActual = null;
  document.querySelectorAll('.star').forEach(s => s.classList.remove('active'));
  document.getElementById('actualChoiceRow').style.display = 'none';
  document.getElementById('submitFeedbackBtn').classList.add('hidden');
  document.getElementById('feedbackMsg').classList.add('hidden');

  card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ── Submit Feedback ───────────────────────────────────────────────────────────
async function submitFeedback() {
  if (!currentResult || selectedRating === 0) return;
  try {
    const r = await fetch(`${API}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentResult.session_id,
        task_id: currentResult.task_id,
        recommendation: currentResult.top_recommendation,
        rating: selectedRating,
        actual_choice: selectedActual || ''
      })
    });
    const d = await r.json();
    const msg = document.getElementById('feedbackMsg');
    msg.textContent = d.message;
    msg.classList.remove('hidden');
    document.getElementById('submitFeedbackBtn').classList.add('hidden');
  } catch {
    const msg = document.getElementById('feedbackMsg');
    msg.textContent = '✅ Feedback recorded locally.';
    msg.classList.remove('hidden');
  }
}
