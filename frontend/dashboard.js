/* ── NeuralDecide — Dashboard JS ─────────────────────────────────────────── */

const API = 'http://localhost:5000/api';
let currentFilter = 'all';
let allHistory = [];

// ── Chart polyfill (lightweight canvas charts without CDN dependency) ─────────
function drawBarChart(canvas, labels, datasets, options = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.offsetWidth || 400;
  const H = 220;
  canvas.width = W;
  canvas.height = H;

  const pad = { top: 20, right: 20, bottom: 40, left: 44 };
  const chartW = W - pad.left - pad.right;
  const chartH = H - pad.top - pad.bottom;
  const maxVal = options.maxVal || Math.max(...datasets.flatMap(d => d.data), 0.01);

  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = '#1E2A3A';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + chartH - (chartH * i / 4);
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + chartW, y); ctx.stroke();
    ctx.fillStyle = '#5A6678';
    ctx.font = '10px Space Mono, monospace';
    ctx.fillText((maxVal * i / 4 * 100).toFixed(0) + '%', 4, y + 3);
  }

  // Bars
  const groupW = chartW / labels.length;
  const barW = Math.min((groupW / (datasets.length + 1)), 42);
  const gap = (groupW - barW * datasets.length) / (datasets.length + 1);

  datasets.forEach((ds, di) => {
    ds.data.forEach((val, li) => {
      const x = pad.left + groupW * li + gap * (di + 1) + barW * di;
      const h = (val / maxVal) * chartH;
      const y = pad.top + chartH - h;
      ctx.fillStyle = ds.color;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x, y, barW, h);
      ctx.globalAlpha = 1;
      // Value label
      ctx.fillStyle = '#E8EDF5';
      ctx.font = '10px Space Mono, monospace';
      ctx.fillText((val * 100).toFixed(1) + '%', x, y - 4);
    });
  });

  // X labels
  ctx.fillStyle = '#8B97A8';
  ctx.font = '11px Outfit, sans-serif';
  labels.forEach((lbl, i) => {
    const x = pad.left + groupW * i + groupW / 2;
    ctx.fillText(lbl, x - ctx.measureText(lbl).width / 2, H - 10);
  });

  // Legend
  if (options.legend) {
    let lx = pad.left;
    options.legend.forEach((item, i) => {
      ctx.fillStyle = datasets[i].color;
      ctx.fillRect(lx, 6, 10, 10);
      ctx.fillStyle = '#8B97A8';
      ctx.font = '10px Outfit, sans-serif';
      ctx.fillText(item, lx + 14, 15);
      lx += ctx.measureText(item).width + 28;
    });
  }
}

// ── Init ──────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  checkStatus();
  loadMetrics();
  loadHistory('all');
  initFilters();
  setInterval(loadMetrics, 30000); // Refresh every 30s
});

async function checkStatus() {
  try {
    const r = await fetch(`${API}/status`, { signal: AbortSignal.timeout(3000) });
    const d = await r.json();
    const dot = document.querySelector('#statusDot .dot');
    const txt = document.querySelector('#statusDot .status-text');
    dot.classList.add('online');
    txt.textContent = d.model_loaded ? 'Model Ready' : 'Demo Mode';
  } catch {
    document.querySelector('#statusDot .dot').classList.add('offline');
    document.querySelector('#statusDot .status-text').textContent = 'Offline';
  }
}

// ── Metrics ───────────────────────────────────────────────────────────────────
async function loadMetrics() {
  try {
    const r = await fetch(`${API}/metrics`);
    const d = await r.json();
    const tm = d.training_metrics;
    const ls = d.live_stats;

    // KPIs
    if (tm.avg_acc_ewc != null) {
      document.getElementById('kpiAcc').textContent    = (tm.avg_acc_ewc * 100).toFixed(1) + '%';
      document.getElementById('kpiForget').textContent = (tm.avg_forget_ewc * 100).toFixed(1) + '%';
      const accDelta   = ((tm.avg_acc_ewc - tm.avg_acc_no_ewc) * 100).toFixed(1);
      const forgetDelta = ((tm.avg_forget_no_ewc - tm.avg_forget_ewc) * 100).toFixed(1);
      document.getElementById('kpiAccDelta').textContent    = `↑ +${accDelta}% vs No-EWC`;
      document.getElementById('kpiForgetDelta').textContent = `↓ −${forgetDelta}% vs No-EWC`;
    } else {
      document.getElementById('kpiAcc').textContent    = '—';
      document.getElementById('kpiForget').textContent = '—';
    }

    document.getElementById('kpiPreds').textContent  = ls.total_predictions;
    document.getElementById('kpiRating').textContent = ls.avg_user_rating > 0 ? ls.avg_user_rating.toFixed(1) : '—';

    // Comparison bars
    if (tm.avg_acc_ewc != null) buildComparisonBars(tm);

    // Charts
    if (tm.acc_matrix_ewc) {
      buildAccuracyChart(tm);
      buildForgetChart(tm);
    }

  } catch (e) {
    // Show placeholder
    document.getElementById('compareBars').innerHTML =
      '<p style="color:var(--text3);font-size:13px">Run the Colab notebook and start Flask to see live metrics.</p>';
  }
}

function buildComparisonBars(tm) {
  const container = document.getElementById('compareBars');
  const metrics = [
    { label: 'Avg Accuracy',    noEwc: tm.avg_acc_no_ewc,    ewc: tm.avg_acc_ewc,    better: 'high' },
    { label: 'Task 1 Accuracy', noEwc: tm.acc_matrix_no_ewc?.['3']?.['1'] || 0, ewc: tm.acc_matrix_ewc?.['3']?.['1'] || 0, better: 'high' },
    { label: 'Task 2 Accuracy', noEwc: tm.acc_matrix_no_ewc?.['3']?.['2'] || 0, ewc: tm.acc_matrix_ewc?.['3']?.['2'] || 0, better: 'high' },
    { label: 'Avg Forgetting',  noEwc: tm.avg_forget_no_ewc,  ewc: tm.avg_forget_ewc,  better: 'low'  },
  ];

  container.innerHTML = `
    <div class="compare-legend">
      <span><span class="legend-dot-box legend-no-ewc"></span>No EWC (Baseline)</span>
      <span><span class="legend-dot-box legend-ewc"></span>EWC + Memory Replay</span>
    </div>
    ${metrics.map(m => {
      const ne = (m.noEwc * 100).toFixed(1);
      const ew = (m.ewc * 100).toFixed(1);
      return `
        <div class="compare-row">
          <div class="compare-label">${m.label}</div>
          <div class="compare-bar-wrap"><div class="bar-no-ewc" style="width:${ne}%"></div></div>
          <div class="compare-val" style="color:var(--red)">${ne}%</div>
          <div class="compare-bar-wrap"><div class="bar-ewc" style="width:${ew}%"></div></div>
          <div class="compare-val" style="color:var(--green)">${ew}%</div>
        </div>`;
    }).join('')}
  `;
}

function buildAccuracyChart(tm) {
  const canvas = document.getElementById('accChart');
  const matrix_ewc   = tm.acc_matrix_ewc   || {};
  const matrix_no    = tm.acc_matrix_no_ewc || {};
  const nTasks = 3;
  const labels = ['Task 1', 'Task 2', 'Task 3'];

  // Final accuracy per task (after all 3 tasks trained)
  const ewc_accs  = [1,2,3].map(t => parseFloat(matrix_ewc['3']?.[t]  || 0));
  const no_accs   = [1,2,3].map(t => parseFloat(matrix_no['3']?.[t]   || 0));

  drawBarChart(canvas, labels, [
    { data: no_accs,  color: '#FF4B6E' },
    { data: ewc_accs, color: '#00F5A0' },
  ], {
    maxVal: 1,
    legend: ['No EWC', 'EWC + Replay']
  });
}

function buildForgetChart(tm) {
  const canvas = document.getElementById('forgetChart');
  const matrix_ewc = tm.acc_matrix_ewc   || {};
  const matrix_no  = tm.acc_matrix_no_ewc || {};

  // Forgetting = max_acc - final_acc for tasks 1 and 2
  function forgetting(matrix, task) {
    const accs = [task, task+1 <= 3 ? task+1 : task, 3].map(t => parseFloat(matrix[t]?.[task] || 0));
    return Math.max(0, Math.max(...accs) - parseFloat(matrix['3']?.[task] || 0));
  }

  const labels = ['Task 1', 'Task 2'];
  const no_forget  = [1,2].map(t => forgetting(matrix_no,  t));
  const ewc_forget = [1,2].map(t => forgetting(matrix_ewc, t));

  drawBarChart(canvas, labels, [
    { data: no_forget,  color: '#FF4B6E' },
    { data: ewc_forget, color: '#00F5A0' },
  ], {
    maxVal: Math.max(...no_forget, 0.1),
    legend: ['No EWC', 'EWC + Replay']
  });
}

// ── History ───────────────────────────────────────────────────────────────────
function initFilters() {
  document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentFilter = btn.dataset.task;
      renderHistory();
    });
  });
}

async function loadHistory(filter) {
  try {
    const url = filter && filter !== 'all'
      ? `${API}/history?task_id=${filter}&limit=50`
      : `${API}/history?limit=50`;
    const r = await fetch(url);
    const d = await r.json();
    allHistory = d.history || [];
    renderHistory();
  } catch {
    allHistory = [];
    renderHistory();
  }
}

function renderHistory() {
  const filtered = currentFilter === 'all'
    ? allHistory
    : allHistory.filter(h => String(h.task_id) === String(currentFilter));

  const body = document.getElementById('historyBody');

  if (!filtered.length) {
    body.innerHTML = `<tr><td colspan="4" class="no-data">No predictions yet. <a href="index.html">Make your first →</a></td></tr>`;
    return;
  }

  const taskIcons = { '1':'🎬', '2':'🍽️', '3':'📚' };
  const taskNames = { '1':'Movies', '2':'Food', '3':'Courses' };

  body.innerHTML = filtered.map(h => {
    const conf = parseFloat(h.confidence);
    const confClass = conf >= 70 ? 'conf-high' : conf >= 50 ? 'conf-mid' : 'conf-low';
    const time = new Date(h.timestamp).toLocaleTimeString([], { hour:'2-digit', minute:'2-digit' });
    const icon = taskIcons[h.task_id] || '🤖';
    const tname = taskNames[h.task_id] || h.task;
    return `
      <tr>
        <td>${time}</td>
        <td>${icon} ${tname}</td>
        <td><strong>${h.top_recommendation}</strong></td>
        <td><span class="conf-badge ${confClass}">${conf.toFixed(1)}%</span></td>
      </tr>
    `;
  }).join('');
}

// Refresh history when filter changes
document.querySelectorAll('.filter-btn')?.forEach(btn => {
  btn.addEventListener('click', () => loadHistory(btn.dataset.task));
});
