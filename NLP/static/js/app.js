const articleInput = document.getElementById('articleInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusEl = document.getElementById('status');
const resultPanel = document.getElementById('resultPanel');
const riskBadge = document.getElementById('riskBadge');
const categoryGrid = document.getElementById('categoryGrid');
const metricSummary = document.getElementById('metricSummary');

function escapeHtml(value) {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function renderMetrics(metrics) {
  if (!metrics || !metrics.available) {
    metricSummary.textContent = 'Model not trained yet. Run `python train_model.py` first.';
    return;
  }

  const overall = metrics.overall || {};
  metricSummary.innerHTML = `
    Samples: <strong>${metrics.sample_count ?? '-'}</strong> | 
    Macro Accuracy: <strong>${overall.macro_accuracy ?? '-'}</strong> | 
    Macro F1: <strong>${overall.macro_f1 ?? '-'}</strong>
  `;
}

async function loadMetrics() {
  try {
    const resp = await fetch('/api/metrics');
    const metrics = await resp.json();
    renderMetrics(metrics);
  } catch {
    metricSummary.textContent = 'Unable to load model metrics.';
  }
}

function buildEvidence(items) {
  if (!items || items.length === 0) {
    return '<div class="evidence">No specific manipulative line detected.</div>';
  }

  const html = items
    .map((item) => {
      const terms = item.matched_terms && item.matched_terms.length
        ? ` | terms: ${item.matched_terms.join(', ')}`
        : '';
      return `
        <div class="evidence-item">
          <strong>Line ${item.line_number}</strong>: ${escapeHtml(item.text)}<br/>
          Score: ${item.score}${escapeHtml(terms)}
        </div>
      `;
    })
    .join('');

  return `<div class="evidence">${html}</div>`;
}

function renderResults(result) {
  resultPanel.hidden = false;

  riskBadge.innerHTML = `<div class="risk">Manipulation Risk: ${result.risk_level} (score: ${result.risk_score})</div>`;

  const cards = Object.values(result.categories).map((cat) => {
    const yesNo = cat.flagged ? 'Yes' : 'No';
    const badgeClass = cat.flagged ? 'badge-yes' : 'badge-no';

    return `
      <article class="category-card">
        <h3>${cat.display_name}</h3>
        <p><span class="badge ${badgeClass}">${yesNo}</span></p>
        <p>Score: <strong>${cat.score}</strong></p>
        ${buildEvidence(cat.evidence_lines)}
      </article>
    `;
  }).join('');

  categoryGrid.innerHTML = cards;
}

analyzeBtn?.addEventListener('click', async () => {
  const article = articleInput.value.trim();
  if (!article) {
    statusEl.textContent = 'Please paste an article first.';
    return;
  }

  statusEl.textContent = 'Analyzing...';
  analyzeBtn.disabled = true;

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ article }),
    });

    const data = await resp.json();

    if (!resp.ok) {
      statusEl.textContent = data.error || 'Analysis failed.';
      return;
    }

    renderResults(data);
    statusEl.textContent = 'Analysis complete.';
  } catch {
    statusEl.textContent = 'Server error while analyzing.';
  } finally {
    analyzeBtn.disabled = false;
  }
});

loadMetrics();
