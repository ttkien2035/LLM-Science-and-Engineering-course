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

function kindSlug(kind) {
  return String(kind || 'docs').toLowerCase().replace(/[^a-z0-9]+/g, '-');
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

function deepProseBlock(heading, paragraphs, isDeep) {
  if (!isDeep || !Array.isArray(paragraphs) || !paragraphs.length) return '';
  return `<div class="deep-prose">
    <div class="deep-prose-head"><span class="label">${esc(heading)}</span></div>
    ${paragraphs.map(p => `<p>${esc(p)}</p>`).join('')}
  </div>`;
}

function stageResourcesBlock(items, title = 'Stage Deep-Dive Materials & Reference Anchors') {
  if (!Array.isArray(items) || !items.length) return '';
  const cards = items.map(item => {
    const res = typeof resolveResource === 'function' ? resolveResource(item.ref) : null;
    if (!res) return '';
    return `<a class="stage-res-card" href="${esc(res.url)}" rel="noopener noreferrer" target="_blank">
      <div class="stage-res-top">
        <span class="kind-badge kind-${kindSlug(res.kind)}">${esc(res.kind)}</span>
        <span class="stage-res-title">${esc(res.name)} ${ico('ext')}</span>
      </div>
      <p>${esc(item.note)}</p>
    </a>`;
  }).filter(Boolean).join('');
  if (!cards) return '';
  return `<div class="stage-resources">
    <div class="stage-res-label">${esc(title)}</div>
    <div class="stage-res-grid">${cards}</div>
  </div>`;
}

function courseSourceLine(ref) {
  const entry = typeof resolveResource === 'function' ? resolveResource(ref.key) : UNIVERSITY[ref.key];
  if (!entry) return '';
  return `<div class="sourceLine">
    <a class="textlink" href="${esc(entry.url)}" rel="noopener noreferrer" target="_blank">${esc(entry.name)} ${ico('ext')}</a>
    <span class="kind-badge kind-${kindSlug(entry.kind)}">${esc(entry.kind)}</span>
    <p>${esc(ref.guide)}</p>
  </div>`;
}

function paperMiniCard(paperId, guideText, isDeep) {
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
    ${isDeep && guideText ? `<div class="paper-guide-tag"><strong>Reading Map:</strong> ${esc(guideText)}</div>` : ''}
    <div class="paper-mini-actions">
      <a class="textlink" href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Original Paper ${ico('ext')}</a>
      <a class="textlink" href="#paper/${esc(p.id)}">${reviewed ? 'Reviewed · Edit Critique' : 'Open ICLR Review'} ${ico('chev')}</a>
    </div>
  </div>`;
}

function countSessionResources(s) {
  const keys = new Set((s.research.sourceRefs || []).map(r => r.key));
  const deep = typeof SESSION_DEEP !== 'undefined' ? SESSION_DEEP[s.id] : null;
  if (deep) {
    for (let k = 1; k <= 7; k++) {
      const st = deep['stage' + k];
      if (st && Array.isArray(st.resources)) {
        st.resources.forEach(item => keys.add(item.ref));
      }
    }
  }
  return keys.size;
}

function learningPath(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const stageMap = (data && data.stages && data.stages[s.id]) || {};
  const deep = (typeof SESSION_DEEP !== 'undefined' && SESSION_DEEP[s.id]) || {};
  const isDeep = !data || data.depthMode !== 'compact';
  const s1 = deep.stage1 || {};
  const s2 = deep.stage2 || {};
  const s3 = deep.stage3 || {};
  const s4 = deep.stage4 || {};
  const s5 = deep.stage5 || {};
  const s6 = deep.stage6 || {};
  const s7 = deep.stage7 || {};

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
  const codeBlock = (isDeep && s4.fullSnippet) ? s4.fullSnippet : s.implementation.snippet;
  const codeTitle = (isDeep && s4.fullSnippet)
    ? 'Full Annotated Reference Implementation (PyTorch / Triton / Python)'
    : 'Reference Signature & Invariant Scaffold';

  return `<div class="seminar ${isDeep ? 'mode-deep' : 'mode-compact'}">
    <div class="depth-bar">
      <div class="depth-info">
        <span class="label">Seminar Depth</span>
        <span class="small muted">${isDeep ? 'Full textbook exposition, term-by-term math, annotated code & stage resources' : 'Compact revision outline (equations, invariants & stage links)'}</span>
      </div>
      <div class="depth-toggle" role="group" aria-label="Reading depth mode">
        <button type="button" class="depth-btn ${isDeep ? 'active' : ''}" data-depth="deep">Deep Seminar</button>
        <button type="button" class="depth-btn ${!isDeep ? 'active' : ''}" data-depth="compact">Compact Outline</button>
      </div>
    </div>

    <div class="stage-jumpbar" aria-label="Jump to learning stage">${jumpPills}</div>

    <section class="stage-block first-stage">
      ${stageHeader(s, STAGE_DEFS[0])}
      <h2>Root Bottleneck &amp; Paradigm Shift</h2>
      <p>${esc(s.firstPrinciples.hook)}</p>
      <div class="callout warn">
        <strong>Why the prior paradigm breaks down</strong>
        <p>${esc(s.firstPrinciples.failureOfPrior)}</p>
      </div>
      ${deepProseBlock('Deep Intuition & Historical Mechanics', s1.commentary, isDeep)}
      ${stageResourcesBlock(s1.resources, 'Stage 1 · Conceptual Primers & First-Principles Readings')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[1])}
      <h2>Mathematical Derivation, Assumptions &amp; Worked Proof</h2>
      ${(s.deepTheory.derivation || []).map(para => `<p>${esc(para)}</p>`).join('')}
      <div class="equations math-block">${esc(s.deepTheory.equations)}</div>
      ${deepProseBlock('Term-by-Term Mathematical, Geometric & Precision Analysis', s2.termByTerm, isDeep)}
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
      ${stageResourcesBlock(s2.resources, 'Stage 2 · Lecture Slides, Monographs & Formal Derivations')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[2])}
      <h2>Foundational + Frontier Literature &amp; Adversarial Critique</h2>
      ${deepProseBlock('Literature Arc & Unresolved Tensions', s3.synthesis, isDeep)}
      <div class="paper-pair">
        ${(s.research.papers || []).map(pid => paperMiniCard(pid, s3.paperGuides && s3.paperGuides[pid], isDeep)).join('')}
      </div>
      <div class="callout accent" style="--accent:${pillar ? pillar.color : '#5954d6'}">
        <strong>Reviewer Critique Prompt</strong>
        <p>${esc(s.research.critiquePrompt)}</p>
      </div>
      ${(s.research.sourceRefs || []).length ? `<h3>University Course &amp; Technical Report Anchors</h3>${s.research.sourceRefs.map(courseSourceLine).join('')}` : ''}
      ${stageResourcesBlock(s3.resources, 'Stage 3 · Survey & Technical Synthesis Readings')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[3])}
      <h2>Unified Codebase Implementation (<code>lmse-lab/</code>)</h2>
      <div class="module-banner">
        <span class="label">Target Module</span>
        <code>${esc(s.implementation.modulePath)}</code>
      </div>
      <p>${esc(s.implementation.spec)}</p>
      ${deepProseBlock('Engineering, Tensor Layout & Autograd Walkthrough', s4.walkthrough, isDeep)}
      <h3>Mandatory Mathematical &amp; Systems Invariants</h3>
      <ul class="compact check-bullets">${invariantsList}</ul>
      <details open>
        <summary>${esc(codeTitle)}</summary>
        <pre><code>${esc(codeBlock)}</code></pre>
      </details>
      ${stageResourcesBlock(s4.resources, 'Stage 4 · Production Open-Source Reference Codebases')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[4])}
      <h2>Controlled Experimentation &amp; Ablation Matrix</h2>
      <div class="exp-grid">
        <div class="exp-card">
          <span class="label">Pre-Registered Hypothesis</span>
          <p>${esc(s.experimentation.hypothesis)}</p>
        </div>
        <div class="exp-card">
          <span class="label">Compute &amp; Resource Budget</span>
          <p>${esc(s.experimentation.computeBudget)}</p>
        </div>
      </div>
      <div class="chip-row"><strong>Baselines:</strong> ${baselinesList}</div>
      <h3>Ablation Matrix</h3>
      <p>${esc(s.experimentation.ablationMatrix)}</p>
      ${deepProseBlock('Execution Protocol, Expected Curves & Healthy vs Broken Telemetry', s5.protocol, isDeep)}
      ${stageResourcesBlock(s5.resources, 'Stage 5 · Benchmarking, Profiling & Dataset References')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[5])}
      <h2>Critical Evaluation (Reviewer #2 Mindset)</h2>
      ${deepProseBlock('Reviewer #2 Deep-Dive: Catching Dominant Confounds', s6.reviewerCommentary, isDeep)}
      <ul class="compact">${checklistHtml}</ul>
      <div class="callout neutral">
        <strong>Evidence Deliverable</strong>
        <p>${esc(s.criticalEval.deliverable)}</p>
      </div>
      ${stageResourcesBlock(s6.resources, 'Stage 6 · Statistical & Evaluation Methodology Guides')}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[6])}
      <h2>Innovation Lab: Research Gap &amp; Testable Micro-Hypotheses</h2>
      <div class="callout warn">
        <strong>Open Research Gap</strong>
        <p>${esc(s.innovation.openGap)}</p>
      </div>
      <h3>Candidate Micro-Hypotheses to Test</h3>
      <ul class="compact">${microHtml}</ul>
      ${deepProseBlock('1-Day Prototype & Falsification Blueprint in lmse-lab/', s7.blueprint, isDeep)}
      <div class="testbox">
        <div class="label">Pre-Experiment Prediction Challenge</div>
        <p>${esc(s.innovation.predictionPrompt)}</p>
      </div>
      ${stageResourcesBlock(s7.resources, 'Stage 7 · Frontier Follow-Ups & Live Research Repos')}
    </section>
  </div>`;
}

function seminarSidebar(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const weekObj = WEEKS.find(w => w.week === s.week);
  const evalObj = EVAL_SUITES.find(e => e.id === s.evalSuite);
  const doneStages = stageDoneCount(s.id);
  const resCount = countSessionResources(s);
  const relatedPapers = (s.research.papers || []).map(id => PAPERS.find(p => p.id === id)).filter(Boolean);
  const relatedDossiers = FRONTIER_DOSSIERS.filter(d => (d.linkedSessions || []).includes(s.id));

  return `<aside class="rightcol">
    <div class="panel">
      <div class="label">7-Stage Mastery</div>
      <div class="stats"><span class="big">${doneStages}</span><span class="muted">/ 7 stages</span></div>
      ${meter(doneStages, 7)}
      <p class="small muted lead">${resCount} curated deep-dive references &amp; ${relatedPapers.length} papers attached</p>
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
      <div class="label">Papers &amp; Critique</div>
      ${relatedPapers.map(p => `<p class="lead"><a class="textlink" href="#paper/${esc(p.id)}">${esc(p.title)} (${p.year})</a></p>`).join('')}
    </div>

    ${relatedDossiers.length ? `<div class="panel">
      <div class="label">Linked Frontier Dossiers</div>
      ${relatedDossiers.map(d => `<p class="lead"><a class="textlink" href="#frontier/${esc(d.id)}">${esc(d.name)}</a></p>`).join('')}
    </div>` : ''}
  </aside>`;
}
