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

function universityUnitHero(s) {
  const unit = (typeof COURSE_UNITS !== 'undefined' && COURSE_UNITS[s.id]) || null;
  if (!unit) return '';
  const lec = unit.primaryLecture;
  const assign = unit.primaryAssignment;
  const uniPills = (unit.universities || []).map(u => `<span class="uni-pill">${esc(u)}</span>`).join('');
  const readingCards = (unit.primaryReadings || []).map(r => `
    <a class="uni-reading-card" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">
      <div class="stage-res-top">
        <span class="kind-badge kind-${kindSlug(r.kind)}">${esc(r.kind)}</span>
        <span class="muted small">${esc(r.source)}</span>
      </div>
      <strong>${esc(r.title)} ${ico('ext')}</strong>
      <p>${esc(r.scope)}</p>
    </a>`).join('');

  const hasInlineYt = !!(lec && (lec.youtubeId || lec.playlistId));
  const ytEmbedSrc = lec && lec.youtubeId
    ? `https://www.youtube-nocookie.com/embed/${lec.youtubeId}`
    : (lec && lec.playlistId ? `https://www.youtube-nocookie.com/embed/videoseries?list=${lec.playlistId}${lec.playlistIndex ? '&index=' + lec.playlistIndex : ''}` : '');

  return `<section class="uni-unit-hero" aria-label="Primary University Master Course Unit">
    <div class="uni-head">
      <div>
        <span class="label">Required Core · Primary University Course Unit (2–3 Must-Do Materials)</span>
        <div class="uni-pills">${uniPills}</div>
      </div>
      <span class="uni-badge-code">${esc(unit.badge)}</span>
    </div>

    ${lec ? `<div class="uni-lecture-card">
      <div class="uni-lec-meta">
        <span class="kind-badge kind-video">Official Lecture</span>
        <span class="muted small">${esc(lec.instructor)}</span>
      </div>
      <h3>${esc(lec.title)}</h3>
      <p class="small">${esc(lec.watchDirective)}</p>
      <div class="actions" style="margin-top:12px">
        ${hasInlineYt ? `<button type="button" class="btn primary" data-yt-src="${esc(ytEmbedSrc)}" data-slot="yt-slot-${s.id}">${ico('play')} Watch Lecture Inline</button>` : ''}
        <a class="btn ${hasInlineYt ? '' : 'primary'}" href="${esc(lec.url)}" target="_blank" rel="noopener noreferrer">${hasInlineYt ? 'Open on YouTube' : 'Open Official Lecture / Portal'} ${ico('ext')}</a>
      </div>
      ${hasInlineYt ? `<div class="yt-slot" id="yt-slot-${s.id}" hidden></div>` : ''}
    </div>` : ''}

    ${readingCards ? `<div class="uni-subhead"><span class="label">Official Slides, Textbook Chapters &amp; Executable Lectures</span></div>
    <div class="uni-readings-grid">${readingCards}</div>` : ''}

    ${assign ? `<div class="uni-assignment-card">
      <div class="uni-lec-meta">
        <span class="kind-badge kind-assignment">University Homework / Lab</span>
        <span class="muted small">${esc(assign.source)}</span>
      </div>
      <strong>${esc(assign.title)}</strong>
      <p class="small">${esc(assign.scope)}</p>
      <div class="actions" style="margin-top:10px">
        <a class="textlink" href="${esc(assign.url)}" target="_blank" rel="noopener noreferrer">Open Assignment Spec ${ico('ext')}</a>
        ${assign.repoUrl ? `<a class="textlink" href="${esc(assign.repoUrl)}" target="_blank" rel="noopener noreferrer">Official Starter Repo ${ico('ext')}</a>` : ''}
        <span class="artifact-mini">Target: ${esc(s.implementation.modulePath)}</span>
      </div>
    </div>` : ''}
  </section>`;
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

function companionDrawer(heading, paragraphs, expandNotes) {
  if (!Array.isArray(paragraphs) || !paragraphs.length) return '';
  return `<details class="companion-drawer" ${expandNotes ? 'open' : ''}>
    <summary>Companion Study Notes: ${esc(heading)} <span class="muted small">(optional — study primary university materials above first)</span></summary>
    <div class="companion-body">
      ${paragraphs.map(p => `<p>${esc(p)}</p>`).join('')}
    </div>
  </details>`;
}

function stageResourcesBlock(items, title = 'Optional Further Reading & Reference Codebases', expandNotes = false) {
  if (!Array.isArray(items) || !items.length) return '';
  const resolved = items.map(item => ({
    item,
    res: typeof resolveResource === 'function' ? resolveResource(item.ref) : null
  })).filter(x => x.res);
  if (!resolved.length) return '';
  const cards = resolved.map(({ item, res }) => `<a class="stage-res-card" href="${esc(res.url)}" rel="noopener noreferrer" target="_blank">
      <div class="stage-res-top">
        <span class="kind-badge kind-${kindSlug(res.kind)}">${esc(res.kind)}</span>
        <span class="stage-res-title">${esc(res.name)} ${ico('ext')}</span>
      </div>
      <p>${esc(item.note)}</p>
    </a>`).join('');
  return `<details class="further-reading-drawer" ${expandNotes ? 'open' : ''}>
    <summary>Optional Further Reading: ${esc(title)} <span class="muted small">(${resolved.length} ${resolved.length === 1 ? 'link' : 'links'} — reference only, do not let links distract from Required Core)</span></summary>
    <div class="stage-res-grid" style="margin-top:11px">${cards}</div>
  </details>`;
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

function paperMiniCard(paperId, guideText) {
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
    ${guideText ? `<div class="paper-guide-tag"><strong>What to Read in Original Paper:</strong> ${esc(guideText)}</div>` : ''}
    <div class="paper-mini-actions">
      <a class="textlink" href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Open Original Paper ${ico('ext')}</a>
      <a class="textlink" href="#paper/${esc(p.id)}">${reviewed ? 'Reviewed · Edit Critique' : 'Open ICLR Review'} ${ico('chev')}</a>
    </div>
  </div>`;
}

function countSessionResources(s) {
  const urls = new Set();
  const unit = typeof COURSE_UNITS !== 'undefined' ? COURSE_UNITS[s.id] : null;
  if (unit) {
    if (unit.primaryLecture && unit.primaryLecture.url) urls.add(unit.primaryLecture.url);
    (unit.primaryReadings || []).forEach(r => urls.add(r.url));
    if (unit.primaryAssignment && unit.primaryAssignment.url) urls.add(unit.primaryAssignment.url);
    if (unit.primaryAssignment && unit.primaryAssignment.repoUrl) urls.add(unit.primaryAssignment.repoUrl);
  }
  (s.research.sourceRefs || []).forEach(r => {
    const res = typeof resolveResource === 'function' ? resolveResource(r.key) : UNIVERSITY[r.key];
    if (res && res.url) urls.add(res.url);
  });
  const deep = typeof SESSION_DEEP !== 'undefined' ? SESSION_DEEP[s.id] : null;
  if (deep) {
    for (let k = 1; k <= 7; k++) {
      const st = deep['stage' + k];
      if (st && Array.isArray(st.resources)) {
        st.resources.forEach(item => {
          const res = typeof resolveResource === 'function' ? resolveResource(item.ref) : null;
          if (res && res.url) urls.add(res.url);
        });
      }
    }
  }
  return urls.size;
}

function learningPath(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const stageMap = (data && data.stages && data.stages[s.id]) || {};
  const deep = (typeof SESSION_DEEP !== 'undefined' && SESSION_DEEP[s.id]) || {};
  const expandNotes = !!(data && data.depthMode === 'expanded');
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

  return `<div class="seminar ${expandNotes ? 'mode-expanded' : 'mode-university'}">
    ${universityUnitHero(s)}

    <div class="depth-bar">
      <div class="depth-info">
        <span class="label">Study Mode</span>
        <span class="small muted">${expandNotes ? 'All optional companion notes & reference implementations expanded' : 'University Direct — study original lectures, slides, papers & assignments first; companion hints stay collapsed'}</span>
      </div>
      <div class="depth-toggle" role="group" aria-label="Study mode">
        <button type="button" class="depth-btn ${!expandNotes ? 'active' : ''}" data-depth="university">University Direct</button>
        <button type="button" class="depth-btn ${expandNotes ? 'active' : ''}" data-depth="expanded">Expand Companion Notes</button>
      </div>
    </div>

    <div class="stage-jumpbar" aria-label="Jump to learning stage">${jumpPills}</div>

    <section class="stage-block first-stage">
      ${stageHeader(s, STAGE_DEFS[0])}
      <h2>Root Problem to Extract From the Lecture</h2>
      <p>${esc(s.firstPrinciples.hook)}</p>
      <div class="callout warn">
        <strong>Failure of Prior Paradigm</strong>
        <p>${esc(s.firstPrinciples.failureOfPrior)}</p>
      </div>
      ${stageResourcesBlock(s1.resources, 'Stage 1 · Conceptual References', expandNotes)}
      ${companionDrawer('Intuition & Historical Context', s1.commentary, expandNotes)}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[1])}
      <h2>Core Equations, Assumptions &amp; Proof Check</h2>
      <div class="equations math-block">${esc(s.deepTheory.equations)}</div>
      <h3>Assumptions ↔ Failure Modes</h3>
      <div class="table-wrap">
        <table class="assumptions-table">
          <thead><tr><th>Explicit Assumption</th><th>Breaks / Fails When</th></tr></thead>
          <tbody>${assumptionsRows}</tbody>
        </table>
      </div>
      <div class="testbox">
        <div class="label">Self-Check Proof (Solve on paper after watching lecture / reading slides)</div>
        <p>${esc(s.deepTheory.checkQuestion)}</p>
        <details>
          <summary>Reveal worked proof &amp; numerical walkthrough</summary>
          <p>${esc(s.deepTheory.checkAnswer)}</p>
          <p class="lead"><strong>Worked Numerical Check:</strong> ${esc(s.deepTheory.workedExample)}</p>
        </details>
      </div>
      ${stageResourcesBlock(s2.resources, 'Stage 2 · Slides & Mathematical Monographs', expandNotes)}
      ${companionDrawer('Step-by-Step Derivation & Term-by-Term Analysis', [...(s.deepTheory.derivation || []), ...(s2.termByTerm || [])], expandNotes)}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[2])}
      <h2>Primary Research Papers &amp; Section-by-Section Reading Map</h2>
      <div class="paper-pair">
        ${(s.research.papers || []).map(pid => paperMiniCard(pid, s3.paperGuides && s3.paperGuides[pid])).join('')}
      </div>
      <div class="callout accent" style="--accent:${pillar ? pillar.color : '#5954d6'}">
        <strong>Reviewer Critique Prompt</strong>
        <p>${esc(s.research.critiquePrompt)}</p>
      </div>
      ${(s.research.sourceRefs || []).length ? `<h3>Course Anchors</h3>${s.research.sourceRefs.map(courseSourceLine).join('')}` : ''}
      ${stageResourcesBlock(s3.resources, 'Stage 3 · Additional Surveys & Technical Reports', expandNotes)}
      ${companionDrawer('Literature Synthesis & Unresolved Tensions', s3.synthesis, expandNotes)}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[3])}
      <h2>Assignment Implementation in <code>lmse-lab/</code></h2>
      <div class="module-banner">
        <span class="label">Target Module</span>
        <code>${esc(s.implementation.modulePath)}</code>
      </div>
      <p>${esc(s.implementation.spec)}</p>
      <h3>Mandatory Mathematical &amp; Systems Invariants (Must Pass Before Moving On)</h3>
      <ul class="compact check-bullets">${invariantsList}</ul>
      <details>
        <summary>Target Interface Signature</summary>
        <pre><code>${esc(s.implementation.snippet)}</code></pre>
      </details>
      ${stageResourcesBlock(s4.resources, 'Stage 4 · Production Open-Source Codebases', expandNotes)}
      ${companionDrawer('Tensor Layout & Autograd Walkthrough', s4.walkthrough, expandNotes)}
      ${s4.fullSnippet ? `<details class="companion-drawer" ${expandNotes ? 'open' : ''}>
        <summary>Reference Solution Code <span class="muted small">(expand only after attempting the university assignment yourself)</span></summary>
        <pre><code>${esc(s4.fullSnippet)}</code></pre>
      </details>` : ''}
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
      ${stageResourcesBlock(s5.resources, 'Stage 5 · Official Benchmarks, Profilers & Datasets', expandNotes)}
      ${companionDrawer('Expected Curves & Healthy vs Broken Telemetry', s5.protocol, expandNotes)}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[5])}
      <h2>Critical Evaluation (Reviewer #2 Audit)</h2>
      <ul class="compact">${checklistHtml}</ul>
      <div class="callout neutral">
        <strong>Evidence Deliverable</strong>
        <p>${esc(s.criticalEval.deliverable)}</p>
      </div>
      <div class="reviewer-prompt-bar">
        <span class="small">Break self-review confirmation bias: paste your raw JSONL logs into an external peer/LLM reviewer.</span>
        <button type="button" class="btn" data-copy-reviewer="1">Copy External Reviewer #2 Prompt</button>
      </div>
      ${stageResourcesBlock(s6.resources, 'Stage 6 · Statistical & Evaluation Guides', expandNotes)}
      ${companionDrawer('Reviewer #2 Confound Deep-Dive', s6.reviewerCommentary, expandNotes)}
    </section>

    <section class="stage-block">
      ${stageHeader(s, STAGE_DEFS[6])}
      <h2>Innovation Lab: Research Gap &amp; Micro-Hypotheses</h2>
      <div class="callout warn">
        <strong>Open Research Gap</strong>
        <p>${esc(s.innovation.openGap)}</p>
      </div>
      <h3>Candidate Micro-Hypotheses to Propose &amp; Test</h3>
      <ul class="compact">${microHtml}</ul>
      <div class="testbox">
        <div class="label">Pre-Experiment Prediction Challenge</div>
        <p>${esc(s.innovation.predictionPrompt)}</p>
      </div>
      ${stageResourcesBlock(s7.resources, 'Stage 7 · Frontier Follow-Up Papers & Repos', expandNotes)}
      ${companionDrawer('1-Day Prototype & Falsification Blueprint', s7.blueprint, expandNotes)}
    </section>
  </div>`;
}

function seminarSidebar(s) {
  const pillar = PILLARS.find(p => p.id === s.pillar);
  const weekObj = WEEKS.find(w => w.sessions.includes(s.id)) || WEEKS.find(w => w.week === s.week);
  const evalObj = EVAL_SUITES.find(e => e.id === s.evalSuite);
  const unit = (typeof COURSE_UNITS !== 'undefined' && COURSE_UNITS[s.id]) || null;
  const pacing = (typeof SESSION_PACING !== 'undefined' && SESSION_PACING[s.id]) || null;
  const doneStages = stageDoneCount(s.id);
  const resCount = countSessionResources(s);
  const relatedPapers = (s.research.papers || []).map(id => PAPERS.find(p => p.id === id)).filter(Boolean);
  const relatedDossiers = FRONTIER_DOSSIERS.filter(d => (d.linkedSessions || []).includes(s.id));

  return `<aside class="rightcol">
    ${unit ? `<div class="panel">
      <div class="label">University Provenance &amp; Pacing</div>
      <p class="small lead"><strong>${esc(unit.badge)}</strong></p>
      ${pacing ? `<p class="small lead"><span class="type-badge ${pacing.type === 'Foundation Build' ? 'build' : 'research'}">${esc(pacing.type)}</span> <strong>${pacing.coreHours}h Core</strong> <span class="muted">(+${pacing.honorsHours}h Honors)</span></p>
      <p class="small muted">${esc(pacing.focusStages)}</p>` : ''}
      <p class="small muted lead">${resCount} curated university / paper / repo materials attached</p>
    </div>` : ''}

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
      <div class="label">Papers &amp; Critique</div>
      ${relatedPapers.map(p => `<p class="lead"><a class="textlink" href="#paper/${esc(p.id)}">${esc(p.title)} (${p.year})</a></p>`).join('')}
    </div>

    ${relatedDossiers.length ? `<div class="panel">
      <div class="label">Linked Frontier Dossiers</div>
      ${relatedDossiers.map(d => `<p class="lead"><a class="textlink" href="#frontier/${esc(d.id)}">${esc(d.name)}</a></p>`).join('')}
    </div>` : ''}
  </aside>`;
}
