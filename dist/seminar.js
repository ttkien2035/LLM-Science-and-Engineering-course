'use strict';

const STAGE_DEFS = [
  { key: 'fp', num: 1, title: 'First Principles', time: '25 min' },
  { key: 'theory', num: 2, title: 'Deep Theory', time: '75 min' },
  { key: 'research', num: 3, title: 'Research & Critique', time: '45 min' },
  { key: 'impl', num: 4, title: 'Implementation', time: '90 min' },
  { key: 'exp', num: 5, title: 'Experimentation', time: '60 min' },
  { key: 'eval', num: 6, title: 'Critical Evaluation', time: '35 min' },
  { key: 'innov', num: 7, title: 'Innovation Lab', time: '30 min' }
];

function renderMath(root) {
  if (!root || typeof window === 'undefined') return;
  if (typeof window.renderMathInElement === 'function') {
    try {
      window.renderMathInElement(root, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false },
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false }
        ],
        throwOnError: false,
        strict: false
      });
    } catch (_) {}
  }
}

function stageDoneCount(sessionId) {
  const map = (data && data.stages && data.stages[sessionId]) || {};
  return STAGE_DEFS.filter(st => !!map[st.num]).length;
}

function stageHeader(session, st) {
  const checked = !!(data && data.stages && data.stages[session.id] && data.stages[session.id][st.num]);
  return `<div class="stage-head" id="stage-${st.num}">
    <div>
      <span class="label">Stage 0${st.num} · ${esc(st.title)} · ${esc(st.time)}</span>
    </div>
    <button type="button" class="stage-toggle ${checked ? 'on' : ''}" data-stage="${session.id}:${st.num}" aria-pressed="${checked}">
      ${ico('check')} ${checked ? 'Stage Done' : 'Mark Stage'}
    </button>
  </div>`;
}

function courseSourceLine(ref) {
  const entry = UNIVERSITY[ref.key];
  if (!entry) return '';
  return `<div class="sourceLine">
    <a class="textlink" href="${esc(entry.url)}" rel="noopener noreferrer" target="_blank">${esc(entry.name)} ${ico('ext')}</a>
    <span class="kind-badge">${esc(entry.kind)}</span>
    <p>${esc(ref.guide)}</p>
  </div>`;
}

function paperMiniCard(paperId) {
  const p = PAPERS.find(x => x.id === paperId);
  if (!p) return '';
  const reviewed = !!(data && data.read && data.read[p.id]);
  return `<div class="paper-mini">
    <div class="paper-mini-top">
      <span class="tier-pill ${p.tier === 'Frontier' ? 'frontier' : 'foundational'}">${esc(p.tier)} · ${p.year}</span>
      <span class="muted small">${esc(p.venue)}</span>
    </div>
    <strong>${esc(p.title)}</strong>
    <p class="small">${esc(p.coreClaim)}</p>
    <div class="paper-mini-actions">
      <a class="textlink" href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Original PDF/Paper ${ico('ext')}</a>
      <a class="textlink" href="#paper/${esc(p.id)}">${reviewed ? 'Reviewed · Edit Critique' : 'Open ICLR Review Workbench'} ${ico('chev')}</a>
    </div>
  </div>`;
}

function learningPath(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const stageMap = (data && data.stages && data.stages[s.id]) || {};
  const jumpPills = STAGE_DEFS.map(st => {
    const done = !!stageMap[st.num];
    return `<button type="button" class="jump-pill ${done ? 'done' : ''}" data-jump="stage-${st.num}">${st.num}. ${esc(st.title)}</button>`;
  }).join('');

  const assumptionsRows = (s.deepTheory.assumptions || []).map(a => `
    <tr>
      <td>${esc(a.assumption)}</td>
      <td>${esc(a.breaksWhen)}</td>
    </tr>`).join('');

  const invariantsList = (s.implementation.invariants || []).map(inv => `<li>${esc(inv)}</li>`).join('');
  const baselinesList = (s.experimentation.baselines || []).map(b => `<span class="chip">${esc(b)}</span>`).join('');
  const checklistHtml = (s.criticalEval.checklist || []).map(c => `<li>${esc(c)}</li>`).join('');
  const microHtml = (s.innovation.microHypotheses || []).map(h => `<li>${esc(h)}</li>`).join('');

  return `<div class="seminar">
    <div class="stage-jumpbar" aria-label="Jump to learning stage">${jumpPills}</div>

    <section class="stage-block first-stage">
      ${stageHeader(s, STAGE_DEFS[0])}
      <h2>Root Bottleneck & Paradigm Shift</h2>
      <p>${esc(s.firstPrinciples.hook)}</p>
      <div class="callout warn">
        <strong>Why the prior paradigm breaks down</strong>
        <p>${esc(s.firstPrinciples.failureOfPrior)}</p>
      </div>
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[1])}
      <h2>Mathematical Derivation, Assumptions & Worked Proof</h2>
      ${(s.deepTheory.derivation || []).map(para => `<p>${esc(para)}</p>`).join('')}
      <div class="equations math-block">${esc(s.deepTheory.equations)}</div>
      <h3>Assumptions ↔ Failure Modes</h3>
      <div class="table-wrap">
        <table class="assumptions-table">
          <thead><tr><th>Explicit Assumption</th><th>Breaks / Fails When</th></tr></thead>
          <tbody>${assumptionsRows}</tbody>
        </table>
      </div>
      <h3>Worked Numerical Walkthrough</h3>
      <div class="callout neutral"><p>${esc(s.deepTheory.workedExample)}</p></div>
      <div class="testbox">
        <div class="label">Graduate Concept Check</div>
        <p>${esc(s.deepTheory.checkQuestion)}</p>
        <details>
          <summary>Reveal rigorous worked proof</summary>
          <p>${esc(s.deepTheory.checkAnswer)}</p>
        </details>
      </div>
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[2])}
      <h2>Foundational + Frontier Literature & Adversarial Critique</h2>
      <div class="paper-pair">
        ${(s.research.papers || []).map(paperMiniCard).join('')}
      </div>
      <div class="callout accent" style="--accent:${pillar ? pillar.color : '#5954d6'}">
        <strong>Reviewer Critique Prompt</strong>
        <p>${esc(s.research.critiquePrompt)}</p>
      </div>
      ${(s.research.sourceRefs || []).length ? `<h3>University Course & Technical Report Anchors</h3>${s.research.sourceRefs.map(courseSourceLine).join('')}` : ''}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[3])}
      <h2>Unified Codebase Implementation (<code>lmse-lab/</code>)</h2>
      <div class="module-banner">
        <span class="label">Target Module</span>
        <code>${esc(s.implementation.modulePath)}</code>
      </div>
      <p>${esc(s.implementation.spec)}</p>
      <h3>Mandatory Mathematical & Systems Invariants</h3>
      <ul class="compact check-bullets">${invariantsList}</ul>
      <details open>
        <summary>Reference Signature & Invariant Scaffold</summary>
        <pre><code>${esc(s.implementation.snippet)}</code></pre>
      </details>
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[4])}
      <h2>Controlled Experimentation & Ablation Matrix</h2>
      <div class="exp-grid">
        <div class="exp-card">
          <span class="label">Pre-Registered Hypothesis</span>
          <p>${esc(s.experimentation.hypothesis)}</p>
        </div>
        <div class="exp-card">
          <span class="label">Compute & Resource Budget</span>
          <p>${esc(s.experimentation.computeBudget)}</p>
        </div>
      </div>
      <div class="chip-row"><strong>Baselines:</strong> ${baselinesList}</div>
      <h3>Ablation Matrix</h3>
      <p>${esc(s.experimentation.ablationMatrix)}</p>
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[5])}
      <h2>Critical Evaluation (Reviewer #2 Mindset)</h2>
      <ul class="compact">${checklistHtml}</ul>
      <div class="callout neutral">
        <strong>Evidence Deliverable</strong>
        <p>${esc(s.criticalEval.deliverable)}</p>
      </div>
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[6])}
      <h2>Innovation Lab: Research Gap & Testable Micro-Hypotheses</h2>
      <div class="callout warn">
        <strong>Open Research Gap</strong>
        <p>${esc(s.innovation.openGap)}</p>
      </div>
      <h3>Candidate Micro-Hypotheses to Test</h3>
      <ul class="compact">${microHtml}</ul>
      <div class="testbox">
        <div class="label">Pre-Experiment Prediction Challenge</div>
        <p>${esc(s.innovation.predictionPrompt)}</p>
      </div>
    </section>
  </div>`;
}

function seminarSidebar(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const weekObj = WEEKS.find(w => w.week === s.week);
  const evalObj = EVAL_SUITES.find(e => e.id === s.evalSuite);
  const doneStages = stageDoneCount(s.id);
  const relatedPapers = (s.research.papers || []).map(id => PAPERS.find(p => p.id === id)).filter(Boolean);
  const relatedDossiers = FRONTIER_DOSSIERS.filter(d => (d.linkedSessions || []).includes(s.id));

  return `<aside class="rightcol">
    <div class="panel">
      <div class="label">7-Stage Mastery</div>
      <div class="stats"><span class="big">${doneStages}</span><span class="muted">/ 7 stages</span></div>
      ${meter(doneStages, 7)}
      <div class="stage-times">
        ${STAGE_DEFS.map(st => {
          const on = !!(data && data.stages && data.stages[s.id] && data.stages[s.id][st.num]);
          return `<div class="scale"><span>${on ? '✓ ' : ''}${st.num}. ${esc(st.title)}</span><b>${esc(st.time)}</b></div>`;
        }).join('')}
      </div>
    </div>

    <div class="panel">
      <div class="label">Practice Pipeline Lineage</div>
      <p class="small muted lead">${weekObj ? esc(weekObj.act) : ''} · ${pillar ? esc(pillar.code) : ''}</p>
      <div class="lineage-box">
        <div><small>Consumes</small>${(s.artifactIn || []).map(a => `<span class="artifact-pill in">${esc(a)}</span>`).join('')}</div>
        <div class="lineage-arrow">↓</div>
        <div><small>Produces</small><span class="artifact-pill out">${esc(s.artifactOut)}</span></div>
      </div>
      ${evalObj ? `<p class="small lead"><strong>Harness:</strong> <a class="textlink" href="#pipeline">${esc(evalObj.id)}</a> (<code>${esc(evalObj.modulePath)}</code>)</p>` : ''}
    </div>

    <div class="panel">
      <div class="label">Papers & Critique</div>
      ${relatedPapers.map(p => `<p class="lead"><a class="textlink" href="#paper/${esc(p.id)}">${esc(p.title)} (${p.year})</a></p>`).join('')}
    </div>

    ${relatedDossiers.length ? `<div class="panel">
      <div class="label">Linked Frontier Dossiers</div>
      ${relatedDossiers.map(d => `<p class="lead"><a class="textlink" href="#frontier/${esc(d.id)}">${esc(d.name)}</a></p>`).join('')}
    </div>` : ''}
  </aside>`;
}
