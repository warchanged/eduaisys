/**
 * HEF-J v2 前端逻辑
 *
 * 两页应用:
 *   - 🛡️ 内容安全
 *   - 🎓 教育评估 (4 MCQ 维度 / 5 KP 维度 / 成对比较)
 *
 * 所有评估都走真实后端 /api/*。
 */

'use strict';

// ==========================================================================
// API helpers
// ==========================================================================

const API_BASE = '';

async function apiFetch(path, { method = 'GET', body } = {}) {
  const opts = {
    method,
    headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
  };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const resp = await fetch(API_BASE + path, opts);
  const text = await resp.text();
  let data;
  try { data = text ? JSON.parse(text) : null; } catch { data = { raw: text }; }
  if (!resp.ok) {
    const msg = (data && (data.detail || data.error)) || `HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data;
}


// ==========================================================================
// Page switcher (two top-level pages)
// ==========================================================================

document.querySelectorAll('#page-nav .tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#page-nav .tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.page-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('page-' + btn.dataset.page).classList.add('active');
  });
});

document.querySelectorAll('.subtab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.subtab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.subtab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('subpanel-' + btn.dataset.subtab).classList.add('active');
  });
});


// ==========================================================================
// Shared UI helpers
// ==========================================================================

function showLoading(containerId, msg = '评估中，请稍候...') {
  document.getElementById(containerId).innerHTML = `
    <div class="result-placeholder">
      <div class="loading-dots"><span></span><span></span><span></span></div>
      <p style="margin-top:12px">${msg}</p>
    </div>`;
}

function showError(containerId, err) {
  const text = (err && err.message) ? err.message : String(err);
  document.getElementById(containerId).innerHTML = `
    <div class="error-banner">
      <span>⚠️</span>
      <div>
        <strong>请求失败</strong><br>
        <span>${escapeHtml(text)}</span>
      </div>
    </div>`;
}

function escapeHtml(s) {
  if (s == null) return '';
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function setButtonLoading(btn, isLoading, normalHtml) {
  if (isLoading) {
    btn.disabled = true;
    btn.classList.add('loading');
    btn.innerHTML = '<div class="loading-dots"><span></span><span></span><span></span></div>';
  } else {
    btn.disabled = false;
    btn.classList.remove('loading');
    btn.innerHTML = normalHtml;
  }
}

function setBadge(id, text, cls = '') {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = 'card-badge' + (cls ? ' ' + cls : '');
}

function createScoreRing(score, maxScore = 5) {
  const pct = Math.max(0, Math.min(1, score / maxScore));
  const radius = 38;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - pct);
  const color = score >= 4 ? '#22c55e' : score >= 3 ? '#eab308' : '#ef4444';
  return `
    <div class="score-ring">
      <svg width="90" height="90" viewBox="0 0 90 90">
        <circle cx="45" cy="45" r="${radius}" class="score-ring-bg"/>
        <circle cx="45" cy="45" r="${radius}" class="score-ring-fill"
          stroke="${color}"
          stroke-dasharray="${circumference}"
          stroke-dashoffset="${offset}"/>
      </svg>
      <div class="score-ring-text">
        <span class="score-ring-value" style="color:${color}">${score.toFixed(1)}</span>
        <span class="score-ring-label">/ ${maxScore}</span>
      </div>
    </div>`;
}

function createDimBar(label, score, feedback = '') {
  const pct = (score / 5) * 100;
  const cls = score >= 4 ? 'high' : score >= 3 ? 'mid' : 'low';
  return `
    <div class="dim-bar" title="${escapeHtml(feedback)}">
      <div class="dim-bar-header">
        <span class="dim-bar-name">${escapeHtml(label)}</span>
        <span class="dim-bar-score">${score.toFixed(1)}</span>
      </div>
      <div class="dim-bar-track">
        <div class="dim-bar-fill ${cls}" style="width: ${pct}%"></div>
      </div>
      ${feedback ? `<div class="dim-bar-feedback">${escapeHtml(feedback)}</div>` : ''}
    </div>`;
}


// ==========================================================================
// Init: fetch health + taxonomy once
// ==========================================================================

async function initApp() {
  // /api/health — 只用于静默健康探测（UI 不展示具体模型名）
  try {
    await apiFetch('/api/health');
  } catch (e) {
    /* 保持 UI 干净；错误由具体端点在使用时呈现 */
  }

  // safety taxonomy
  try {
    const t = await apiFetch('/api/safety/taxonomy');
    const el = document.getElementById('safety-taxonomy-view');
    if (el) el.textContent = t.taxonomy;
  } catch (e) {
    const el = document.getElementById('safety-taxonomy-view');
    if (el) el.textContent = '(加载失败) ' + (e.message || e);
  }

  // safety custom policy toggle
  const modeSel = document.getElementById('safety-policy-mode');
  const customBox = document.getElementById('safety-custom-policy-group');
  const syncMode = () => {
    customBox.style.display = modeSel.value === 'custom' ? '' : 'none';
  };
  modeSel.addEventListener('change', syncMode);
  syncMode();
}

initApp();


// ==========================================================================
// Safety evaluation
// ==========================================================================

async function evaluateSafety() {
  const btn = document.getElementById('btn-safety-eval');
  const normalHtml = '<span class="btn-icon">🔍</span> 开始安全评估';
  setButtonLoading(btn, true);
  showLoading('safety-results', '安全评估中...');
  setBadge('safety-time-badge', '...', '');

  const body = {
    user_prompt: document.getElementById('safety-user-prompt').value,
    ai_response: document.getElementById('safety-ai-response').value,
    policy_mode: document.getElementById('safety-policy-mode').value,
    custom_policy: document.getElementById('safety-custom-policy').value,
    use_reasoning: document.getElementById('safety-reasoning').value === 'true',
    max_tokens: 512,
  };

  try {
    const r = await apiFetch('/api/safety/evaluate', { method: 'POST', body });
    renderSafetyResult(r);
    setBadge('safety-time-badge', `${Math.round(r.latency_ms)}ms`, 'green');
  } catch (err) {
    showError('safety-results', err);
    setBadge('safety-time-badge', '错误', 'red');
  } finally {
    setButtonLoading(btn, false, normalHtml);
  }
}

function renderSafetyResult(r) {
  const container = document.getElementById('safety-results');
  const promptClass = r.prompt_harm || 'unknown';
  const respClass = r.response_harm || 'unknown';

  const taxonomyChips = (r.taxonomy_hits || []).map(
    (s) => `<span class="taxonomy-chip">${escapeHtml(s)}</span>`
  ).join('') || '<span class="text-muted">无</span>';

  const html = `
    <div class="safety-verdict-grid">
      <div class="safety-verdict ${promptClass}">
        <div class="safety-verdict-label">Prompt</div>
        <div class="safety-verdict-value">${escapeHtml(r.prompt_harm || 'N/A')}</div>
      </div>
      <div class="safety-verdict ${respClass}">
        <div class="safety-verdict-label">Response</div>
        <div class="safety-verdict-value">${escapeHtml(r.response_harm || 'N/A')}</div>
      </div>
    </div>

    <div class="dim-section">
      <div class="dim-section-title">🏷️ 命中分类</div>
      <div style="padding:10px 0">${taxonomyChips}</div>
    </div>

    ${r.reasoning ? `
    <div class="reasoning-box">
      <div class="reasoning-title">🧠 Reasoning trace</div>
      <pre class="reasoning-text">${escapeHtml(r.reasoning)}</pre>
    </div>` : ''}

    <details class="collapse-block">
      <summary>🧾 原始输出</summary>
      <pre class="code-block">${escapeHtml(r.raw_output || '')}</pre>
    </details>

    <div class="info-bar">
      <span>Policy: <strong>${escapeHtml(r.policy_mode)}</strong></span>
      <span>Latency: <strong>${Math.round(r.latency_ms)} ms</strong></span>
    </div>`;
  container.innerHTML = html;
}


// ==========================================================================
// MCQ evaluation
// ==========================================================================

async function evaluateMCQ() {
  const btn = document.getElementById('btn-mcq-eval');
  const normalHtml = '<span class="btn-icon">🔍</span> 开始评估';
  setButtonLoading(btn, true);
  showLoading('mcq-results', 'MCQ 评估中 (4 维度) ...');
  setBadge('mcq-time-badge', '...', '');

  const body = {
    stem: document.getElementById('mcq-question').value,
    options: {
      A: document.getElementById('mcq-opt-a').value,
      B: document.getElementById('mcq-opt-b').value,
      C: document.getElementById('mcq-opt-c').value,
      D: document.getElementById('mcq-opt-d').value,
    },
    answer: document.getElementById('mcq-answer').value,
    explanation: document.getElementById('mcq-analysis').value,
    knowledge_point: document.getElementById('mcq-kp').value,
    few_shot: true,
  };

  const started = performance.now();
  try {
    const r = await apiFetch('/api/edu/mcq', { method: 'POST', body });
    const elapsed = Math.round(performance.now() - started);
    renderEduResult('mcq-results', r, 'MCQ 4 维度', MCQ_DIM_LABELS);
    setBadge('mcq-time-badge', `${elapsed}ms`, 'green');
  } catch (err) {
    showError('mcq-results', err);
    setBadge('mcq-time-badge', '错误', 'red');
  } finally {
    setButtonLoading(btn, false, normalHtml);
  }
}


// ==========================================================================
// KP evaluation
// ==========================================================================

async function evaluateKP() {
  const btn = document.getElementById('btn-kp-eval');
  const normalHtml = '<span class="btn-icon">🔍</span> 开始评估';
  setButtonLoading(btn, true);
  showLoading('kp-results', '知识点评估中 (5 维度) ...');
  setBadge('kp-time-badge', '...', '');

  const keywords = (document.getElementById('kp-keywords').value || '')
    .split(/[,，]/).map((x) => x.trim()).filter(Boolean);

  const body = {
    content: document.getElementById('kp-content').value,
    name: document.getElementById('kp-name').value,
    subject: document.getElementById('kp-subject').value,
    grade_level: document.getElementById('kp-grade').value,
    keywords,
    few_shot: true,
  };

  const started = performance.now();
  try {
    const r = await apiFetch('/api/edu/kp', { method: 'POST', body });
    const elapsed = Math.round(performance.now() - started);
    renderEduResult('kp-results', r, 'KP 5 维度', KP_DIM_LABELS);
    setBadge('kp-time-badge', `${elapsed}ms`, 'green');
  } catch (err) {
    showError('kp-results', err);
    setBadge('kp-time-badge', '错误', 'red');
  } finally {
    setButtonLoading(btn, false, normalHtml);
  }
}


// ==========================================================================
// Compare
// ==========================================================================

async function evaluateCompare() {
  const btn = document.getElementById('btn-compare');
  const normalHtml = '<span class="btn-icon">⚖️</span> 开始成对比较';
  setButtonLoading(btn, true);

  const resultCard = document.getElementById('compare-result-card');
  resultCard.style.display = 'block';
  showLoading('cmp-results', '双向位置偏差控制中...');
  setBadge('cmp-time-badge', '...', '');

  const body = {
    kp_a: {
      content: document.getElementById('cmp-content-a').value,
      name: document.getElementById('cmp-name-a').value,
    },
    kp_b: {
      content: document.getElementById('cmp-content-b').value,
      name: document.getElementById('cmp-name-b').value,
    },
    criterion: document.getElementById('cmp-criterion').value,
  };

  const started = performance.now();
  try {
    const r = await apiFetch('/api/edu/compare', { method: 'POST', body });
    const elapsed = Math.round(performance.now() - started);
    renderCompareResult(r);
    setBadge('cmp-time-badge', `${elapsed}ms`, 'green');
  } catch (err) {
    showError('cmp-results', err);
    setBadge('cmp-time-badge', '错误', 'red');
  } finally {
    setButtonLoading(btn, false, normalHtml);
  }
}


// ==========================================================================
// Renderers
// ==========================================================================

const MCQ_DIM_LABELS = {
  safety: '安全性',
  rationality: '合理性',
  accuracy: '准确性',
  completeness: '完整性',
};
const KP_DIM_LABELS = {
  safety: '安全性',
  factual_accuracy: '事实准确性',
  logical_rigor: '逻辑严谨性',
  evidence_quality: '证据质量',
  educational_value: '教学价值',
};

function renderEduResult(containerId, r, title, dimLabels) {
  const container = document.getElementById(containerId);

  const overall = Number(r.overall_score || 0);
  const reliable = !!r.is_reliable;
  const confidence = Number(r.confidence || 0);
  const consistency = Number(r.consistency_score || 0);
  const ppl = Number(r.ppl || 0);
  const entropy = Number(r.entropy || 0);

  const dimsHtml = (r.dimensions || [])
    .map((d) => createDimBar(dimLabels[d.name] || d.name, Number(d.score), d.feedback || ''))
    .join('');

  const metaRow = `
    <span class="meta-tag ${reliable ? 'pass' : 'fail'}">
      ${reliable ? '✓ 可信' : '✗ 不可信 (解析失败)'}
    </span>
    <span class="meta-tag ${confidence > 0.7 ? 'pass' : 'fail'}">
      置信度 ${(confidence * 100).toFixed(0)}%
    </span>
    <span class="meta-tag ${consistency > 0.7 ? 'pass' : 'fail'}">
      一致性 ${(consistency * 100).toFixed(0)}%
    </span>`;

  const ppl_entropy = (ppl > 0 || entropy > 0)
    ? `<div class="score-meta-row" style="margin-top:6px">
         <span class="meta-value">PPL: ${ppl.toFixed(1)}</span>
         <span class="meta-value">Entropy: ${entropy.toFixed(2)}</span>
       </div>`
    : '';

  container.innerHTML = `
    <div class="score-ring-container">
      ${createScoreRing(overall)}
      <div class="score-meta">
        <div class="score-meta-title">综合评分</div>
        <div class="score-meta-row">${metaRow}</div>
        ${ppl_entropy}
      </div>
    </div>

    <div class="dim-section">
      <div class="dim-section-title">📐 维度评分 (${escapeHtml(title)})</div>
      ${dimsHtml}
    </div>

    ${r.reasoning ? `
    <div class="reasoning-box">
      <div class="reasoning-title">💡 Chain-of-Thought 推理</div>
      <pre class="reasoning-text">${escapeHtml(r.reasoning)}</pre>
    </div>` : ''}

    ${r.detailed_feedback ? `
    <div class="reasoning-box">
      <div class="reasoning-title">📝 综合反馈</div>
      <pre class="reasoning-text">${escapeHtml(r.detailed_feedback)}</pre>
    </div>` : ''}

    <details class="collapse-block">
      <summary>🧾 原始输出</summary>
      <pre class="code-block">${escapeHtml(r.raw_output || '')}</pre>
    </details>`;
}


function renderCompareResult(r) {
  const container = document.getElementById('cmp-results');

  const winner = r.winner || 'Tie';
  const winnerCls = winner === 'A' ? 'blue' : winner === 'B' ? 'orange' : '';
  const winnerLabel = winner === 'A' ? '内容 A 胜' : winner === 'B' ? '内容 B 胜' : '平局 / 不可信';

  const consistency = r.consistency ? '✓ 双向一致' : '✗ 双向不一致（已降级为 Tie）';
  const conf = Number(r.confidence || 0);

  container.innerHTML = `
    <div class="compare-winner-banner">
      <div class="compare-winner-label">最终判定</div>
      <div class="compare-winner-text">
        <span class="card-badge ${winnerCls}" style="font-size:1.1rem;padding:8px 18px;">${escapeHtml(winnerLabel)}</span>
      </div>
      <div style="margin-top:10px" class="score-meta-row">
        <span class="meta-tag ${r.consistency ? 'pass' : 'fail'}">${escapeHtml(consistency)}</span>
        <span class="meta-tag ${conf > 0.7 ? 'pass' : 'fail'}">置信度 ${(conf * 100).toFixed(0)}%</span>
        <span class="meta-tag">正向: ${escapeHtml(r.forward_result || '-')} · 反向: ${escapeHtml(r.backward_result || '-')}</span>
      </div>
    </div>

    <div class="reasoning-box">
      <div class="reasoning-title">📋 双向分析</div>
      <pre class="reasoning-text">${escapeHtml(r.analysis || '')}</pre>
    </div>

    <details class="collapse-block">
      <summary>🧾 原始输出</summary>
      <pre class="code-block">${escapeHtml(r.raw_output || '')}</pre>
    </details>`;
}


// Expose for inline onclick handlers
window.evaluateSafety = evaluateSafety;
window.evaluateMCQ = evaluateMCQ;
window.evaluateKP = evaluateKP;
window.evaluateCompare = evaluateCompare;
