'use strict';

const main = document.querySelector('main');
const sessionWeek = sid => {
  const w = WEEKS.find(x => x.sessions.includes(sid));
  return w ? w.week : 1;
};

const lessons = SESSIONS.slice().sort((a, b) => a.id - b.id).map(s => {
  const w = WEEKS.find(x => x.sessions.includes(s.id)) || WEEKS.find(x => x.week === s.week);
  const p = typeof SESSION_PACING !== 'undefined' ? SESSION_PACING[s.id] : null;
  return {
    ...s,
    week: w ? w.week : s.week,
    weekTitle: w ? w.title : '',
    act: w ? w.act : '',
    sessionType: p ? p.type : 'Research & Experiment',
    coreHours: p ? p.coreHours : s.hours,
    honorsHours: p ? p.honorsHours : 2,
    focusStages: p ? p.focusStages : ''
  };
});

const totalCoreHours = lessons.reduce((acc, l) => acc + (l.coreHours || 0), 0);
const totalHonorsHours = lessons.reduce((acc, l) => acc + (l.honorsHours || 0), 0);

const navs = [
  ['home', 'Overview', 'grid'],
  ['road', 'Curriculum', 'layers'],
  ['pipeline', 'Practice Pipeline', 'git'],
  ['frontier', 'Frontier Radar', 'radar'],
  ['research', 'Research & Critique', 'flask'],
  ['library', 'Resources', 'book'],
  ['progress', 'Progress & Backup', 'chart']
];

const glyph = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  layers: '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  git: '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M8.5 6h7M6 8.5V12c0 2 1.5 3.5 3.5 3.5H12v0M18 8.5V12c0 2-1.5 3.5-3.5 3.5H12"/>',
  radar: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><path d="M12 3v9l6.4 6.4"/>',
  book: '<path d="M3 4h5q3 0 4 2 1-2 4-2h5v15h-5q-3 0-4 2-1-2-4-2H3zM12 6v15"/>',
  flask: '<path d="M9 3h6m-5 0v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M7 15h10"/>',
  chart: '<path d="M3 3v18h18M7 17v-4m5 4V8m5 9V5"/>',
  play: '<path d="m8 5 11 7-11 7z"/>',
  chev: '<path d="m9 5 7 7-7 7"/>',
  file: '<path d="M5 3h9l5 5v13H5zM14 3v6h5M8 13h8m-8 4h6"/>',
  ext: '<path d="M14 3h7v7m0-7L10 14M10 5H4v15h15v-7"/>',
  check: '<path d="m4 12 5 5L20 6"/>'
};

const ico = k => '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' + (glyph[k] || '') + '</svg>';
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const STORAGE_KEY = 'lmse.studio.v2';
let data = {
  done: {},
  stages: {},
  gates: {},
  notes: {},
  read: {},
  reviews: {},
  dossierNotes: {},
  customDossiers: [],
  depthMode: 'university',
  last: 1
};
let failed = false;

try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) Object.assign(data, JSON.parse(raw));
} catch {
  failed = true;
}

for (const k of ['done', 'stages', 'gates', 'notes', 'read', 'reviews', 'dossierNotes']) {
  if (!data[k] || typeof data[k] !== 'object' || Array.isArray(data[k])) data[k] = {};
}
if (!Array.isArray(data.customDossiers)) data.customDossiers = [];
if (data.depthMode !== 'expanded') data.depthMode = 'university';

function save() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    failed = true;
    warn();
  }
}

function warn() {
  if (failed && !document.querySelector('.notice')) {
    main.insertAdjacentHTML('afterbegin', '<p class="notice">Local storage could not be persisted. Check browser storage permissions.</p>');
  }
}

const btn = (hash, title, primary = false) => `<a class="btn ${primary ? 'primary' : ''}" href="#${hash}">${title}</a>`;
const count = () => lessons.filter(l => data.done[l.id]).length;
const totalStagesDone = () => lessons.reduce((acc, l) => acc + stageDoneCount(l.id), 0);
const nextSession = () => lessons.find(l => l.id === data.last && !data.done[l.id]) || lessons.find(l => !data.done[l.id]) || lessons[lessons.length - 1];
const meter = (n, total) => `<div class="meter" role="meter" aria-label="Progress" aria-valuemin="0" aria-valuemax="${total}" aria-valuenow="${n}"><span style="width:${total ? (100 * n) / total : 0}%"></span></div>`;
const page = (h, p = '') => `<div class="pagehead"><h1>${h}</h1>${p ? `<p>${p}</p>` : ''}</div>`;
const label = n => String(n).padStart(2, '0');
const allDossiers = () => [...FRONTIER_DOSSIERS, ...data.customDossiers];

function pillarBadge(pillarId) {
  const p = PILLARS.find(x => x.id === pillarId);
  if (!p) return '';
  return `<span class="pillar-pill" style="--pcol:${p.color}">${esc(p.code)}</span>`;
}

function sessionRow(l) {
  const stCount = stageDoneCount(l.id);
  const unit = typeof COURSE_UNITS !== 'undefined' ? COURSE_UNITS[l.id] : null;
  const dots = STAGE_DEFS.map(st => `<i class="sdot ${data.stages[l.id] && data.stages[l.id][st.num] ? 'on' : ''}" title="${esc(st.title)}"></i>`).join('');
  const isBuild = l.sessionType === 'Foundation Build';
  return `<a class="row" href="#lesson/${l.id}">
    <span class="statusdot ${data.done[l.id] ? 'done' : ''}" aria-label="${data.done[l.id] ? 'Completed' : 'Incomplete'}"></span>
    <div class="row-body">
      <small>Session ${label(l.id)} · ${l.coreHours}h Core (+${l.honorsHours}h Honors) · ${esc(l.evalSuite)} · ${stCount}/7 stages</small>
      <strong>${esc(l.title)}</strong>
      <div class="row-meta">
        <span class="type-badge ${isBuild ? 'build' : 'research'}">${esc(l.sessionType)}</span>
        ${unit ? `<span class="uni-row-badge">${esc(unit.badge)}</span>` : ''}
        <span class="artifact-mini">${esc(l.artifactOut)}</span>
        <span class="stage-dots" aria-label="${stCount} of 7 stages completed">${dots}</span>
      </div>
    </div>
    <span class="end">${ico('chev')}</span>
  </a>`;
}

function weekHead(w) {
  const doneCount = w.sessions.filter(sid => data.done[sid]).length;
  const totalInWeek = w.sessions.length;
  const coreSum = w.sessions.reduce((acc, sid) => {
    const l = lessons.find(x => x.id === sid);
    return acc + (l ? l.coreHours : 0);
  }, 0);
  const p = PILLARS.find(x => x.id === w.pillar);
  return `<span class="num" style="--pcol:${p ? p.color : '#5954d6'}">${label(w.week)}</span>
    <div>
      <div class="week-top">${pillarBadge(w.pillar)} <span class="act-badge ${w.act.toLowerCase().replace(/\s+/g, '')}">${esc(w.act)}</span>${totalInWeek === 1 ? ' <span class="sprint-pill">Dedicated Sprint</span>' : ''}</div>
      <div class="week-title">${esc(w.title)}</div>
      <small>Week ${w.week} · ${doneCount}/${totalInWeek} ${totalInWeek === 1 ? 'session' : 'sessions'} · ~${coreSum}h Core · ${esc(w.summary)}</small>
    </div>
    <span class="end">${ico('chev')}</span>`;
}

function gateCard(g) {
  const passed = !!(data.gates && data.gates[g.id]);
  return `<div class="gate-card ${passed ? 'passed' : ''}">
    <div class="gate-top">
      <div>
        <span class="gate-code">${esc(g.code)}</span>
        <h3>${esc(g.title)}</h3>
        <span class="artifact-mini">Artifact Lock: ${esc(g.targetArtifact)}</span>
      </div>
      <button type="button" class="stage-toggle ${passed ? 'on' : ''}" data-gate="${esc(g.id)}" aria-pressed="${passed}">
        ${ico('check')} ${passed ? 'Gate Passed' : 'Mark Gate Passed'}
      </button>
    </div>
    <ul class="compact">${g.criteria.map(c => `<li>${esc(c)}</li>`).join('')}</ul>
  </div>`;
}

function home() {
  const l = nextSession();
  const start = count() || data.last > 1 ? 'Resume research track' : 'Start Session 01';
  const reviewedCount = PAPERS.filter(p => data.read[p.id]).length;
  return `<section class="hero">
      <canvas id="mesh" aria-hidden="true"></canvas>
      <div class="hero-copy">
        <div class="eyebrow">Direct Top-University Master Curriculum · 2 Acts + 1 Bridge</div>
        <h1 lang="en">Large Model Science<br>and Engineering</h1>
        <p>Study directly from original Stanford CS336, Stanford CS224R, Tsinghua IIIS, Peking University, MIT 6.5940, UC Berkeley CS294-196, and DeepMind Scaling Book lectures, slides, and homeworks — unified in <code>lmse-lab/</code>.</p>
        <div class="actions">
          ${btn('lesson/' + l.id, ico('play') + ' ' + start, true)}
          ${btn('pipeline', ico('git') + ' Practice Pipeline')}
          <span class="meta">24 weeks (6 months) · 40 sessions · ~${totalCoreHours}h Core (+${totalHonorsHours}h Honors) · 3 Qualifying Gates</span>
        </div>
      </div>
    </section>

    <div class="dashboard">
      <section>
        <div class="section-head">
          <h2>6-Pillar Master Architecture</h2>
          <a class="textlink" href="#road">View all 24 weeks</a>
        </div>
        <div class="pillar-grid">
          ${PILLARS.map(p => {
            const pSessions = lessons.filter(x => x.pillar === p.id);
            const pDone = pSessions.filter(x => data.done[x.id]).length;
            return `<a class="pillar-card" href="#road/p${p.id}" style="--pcol:${p.color}">
              <div class="pillar-top">
                <span class="pillar-pill" style="--pcol:${p.color}">${esc(p.code)}</span>
                <small class="muted">${esc(p.weeks)}</small>
              </div>
              <h3>${esc(p.title)}</h3>
              <p class="small">${esc(p.summary)}</p>
              <div class="pillar-foot">
                ${meter(pDone, pSessions.length)}
                <small>${pDone}/${pSessions.length} sessions</small>
              </div>
            </a>`;
          }).join('')}
        </div>
      </section>

      <section>
        <div class="section-head"><h2>Research Desk</h2></div>
        <div class="panel">
          <div class="label">Mastery Progress</div>
          <div class="stats"><span class="big">${count()}</span><span class="muted">/ 40 sessions (${totalStagesDone()}/280 stages)</span></div>
          ${meter(count(), 40)}
          <p class="small lead"><strong>Up next:</strong> Session ${label(l.id)} · ${esc(l.title)}</p>
          <div class="actions">${btn('lesson/' + l.id, 'Open session')}</div>
        </div>

        <div class="panel">
          <span class="label">Frontier Radar · Updated Late 2026</span>
          <h3>Model &amp; Mechanism Autopsies</h3>
          <p class="small">Dissect Kimi K3 (MuonClip/KDA), DeepSeek-V3.2/mHC/Engram, Qwen3.5/Coder-Next, Nemotron 3 (LatentMoE/NVFP4), GLM-5 (<code>slime</code>), Gemma 4, GSPO/CISPO, and LLaDA 2.0 (100B).</p>
          <a class="textlink" href="#frontier">Open Frontier Radar (${allDossiers().length} dossiers)</a>
        </div>

        <div class="panel">
          <span class="label">Peer Review Workbench</span>
          <h3>ICLR/NeurIPS Paper Critique</h3>
          <p class="small">${reviewedCount}/${PAPERS.length} papers audited with structured Claim, Evidence, Weaknesses, and Ablation reviews.</p>
          <a class="textlink" href="#research">Open Research &amp; Critique</a>
        </div>
      </section>
    </div>`;
}

let activePillarFilter = 'all';
let activeUniFilter = 'all';
let activeRoadQuery = '';

function matchRoadQuery(sid, w) {
  const q = activeRoadQuery.trim().toLowerCase();
  if (!q) return true;
  const l = lessons.find(x => x.id === sid);
  if (!l) return false;
  const unit = typeof COURSE_UNITS !== 'undefined' ? COURSE_UNITS[sid] : null;
  const hay = [
    's' + label(l.id),
    'week ' + l.week,
    l.title,
    w ? w.title : '',
    w ? w.summary : '',
    l.sessionType,
    l.artifactOut,
    l.implementation ? l.implementation.modulePath : '',
    l.deepTheory ? l.deepTheory.equations : '',
    l.firstPrinciples ? l.firstPrinciples.hook : '',
    unit ? unit.badge : '',
    unit ? (unit.universities || []).join(' ') : ''
  ].join(' ').toLowerCase();
  return hay.includes(q);
}

function renderRoadWeeks(openWeek) {
  const matchUni = sid => {
    if (activeUniFilter === 'all') return true;
    const unit = typeof COURSE_UNITS !== 'undefined' ? COURSE_UNITS[sid] : null;
    if (!unit) return false;
    return (unit.universities || []).some(name => name.toLowerCase().includes(activeUniFilter.toLowerCase())) || String(unit.badge || '').toLowerCase().includes(activeUniFilter.toLowerCase());
  };

  const visibleWeeks = WEEKS.filter(w => {
    const okPillar = activePillarFilter === 'all' || w.pillar === activePillarFilter;
    const okSess = w.sessions.some(sid => matchUni(sid) && matchRoadQuery(sid, w));
    return okPillar && okSess;
  });

  if (!visibleWeeks.length) {
    return '<p class="empty">No sessions match this keyword or filter. Try searching GRPO, MLA, YaRN, Triton, k3, or DeltaNet.</p>';
  }

  const isFiltered = activePillarFilter !== 'all' || activeUniFilter !== 'all' || !!activeRoadQuery.trim();
  return visibleWeeks.map(w => {
    const wSessions = w.sessions
      .filter(sid => matchUni(sid) && matchRoadQuery(sid, w))
      .map(id => lessons.find(l => l.id === id))
      .filter(Boolean);
    const isOpen = isFiltered || w.week === openWeek;
    const gate = !isFiltered && typeof QUALIFYING_GATES !== 'undefined'
      ? QUALIFYING_GATES.find(g => g.afterWeek === w.week)
      : null;
    return `<div class="week"><details ${isOpen ? 'open' : ''}>
      <summary class="weeklink">${weekHead(w)}</summary>
      ${wSessions.map(sessionRow).join('')}
    </details></div>${gate ? gateCard(gate) : ''}`;
  }).join('');
}

function roadmap(param) {
  let openWeek = nextSession().week;
  if (typeof param === 'string' && param.startsWith('p')) {
    const pid = Number(param.slice(1));
    if (pid >= 1 && pid <= 6) { activePillarFilter = pid; activeUniFilter = 'all'; }
  } else if (Number(param) >= 1 && Number(param) <= WEEKS.length) {
    openWeek = Number(param);
    const w = WEEKS.find(x => x.week === openWeek);
    if (w) { activePillarFilter = 'all'; activeUniFilter = 'all'; }
  }

  const filterBtns = [
    `<button type="button" class="filter-chip ${activePillarFilter === 'all' ? 'active' : ''}" data-pfilter="all">All 24 Weeks</button>`,
    ...PILLARS.map(p => `<button type="button" class="filter-chip ${activePillarFilter === p.id ? 'active' : ''}" data-pfilter="${p.id}" style="--pcol:${p.color}">${esc(p.code)} · W${p.weeks.match(/\d+–\d+/)[0]}</button>`)
  ].join('');

  const uniList = ['all', 'Stanford CS336', 'Stanford CS224R', 'Tsinghua IIIS', 'Peking University', 'MIT', 'UC Berkeley', 'DeepMind'];
  const uniBtns = uniList.map(u => `<button type="button" class="filter-chip uni-chip ${activeUniFilter === u ? 'active' : ''}" data-ufilter="${esc(u)}">${u === 'all' ? 'All Universities' : esc(u)}</button>`).join('');

  const rosettaRows = (typeof NOTATION_ROSETTA !== 'undefined' ? NOTATION_ROSETTA : []).map(r => `
    <tr>
      <td><strong>${esc(r.concept)}</strong></td>
      <td><code>${esc(r.cs336)}</code></td>
      <td><code>${esc(r.deepmind)}</code></td>
      <td><code>${esc(r.pku)}</code></td>
      <td><code>${esc(r.deepseek)}</code></td>
      <td class="small muted">${esc(r.notes)}</td>
    </tr>`).join('');

  const readinessItems = (typeof WEEK0_READINESS !== 'undefined' ? WEEK0_READINESS : []).map(item => `
    <li><strong>${esc(item.area)}:</strong> ${esc(item.check)} <span class="muted small">(${esc(item.refresher)})</span></li>`).join('');

  return page('24-Week (6-Month) Master Curriculum', 'Realistic ~11–14h/week Core pace with dedicated full-week sprints on Triton kernels, Distributed systems, RLVR, and Agentic RL — plus 3 Qualifying Gates.') +
    `<div class="filters road-search-row">
      <input id="roadquery" type="search" value="${esc(activeRoadQuery)}" aria-label="Search sessions by keyword" placeholder="Quick jump by topic, equation, or module (e.g. GRPO, MLA, YaRN, Triton, k3, DeltaNet)…">
    </div>
    <div class="chip-bar" role="group" aria-label="Filter curriculum by pillar">${filterBtns}</div>
    <div class="chip-bar uni-bar" role="group" aria-label="Filter curriculum by university">${uniBtns}</div>
    <div class="weekgrid" id="roadlist" data-open-week="${openWeek}">
      ${renderRoadWeeks(openWeek)}
    </div>
    <details class="panel prep">
      <summary>Pre-Week 0 Math, PyTorch &amp; GPU Readiness Self-Check</summary>
      <p class="small muted">Verify these four foundations before Week 1 so every university lecture lands smoothly:</p>
      <ul class="compact">${readinessItems}</ul>
    </details>
    <details class="panel prep">
      <summary>Cross-University Notation Rosetta Stone (Stanford CS336 ↔ DeepMind ↔ PKU ↔ DeepSeek)</summary>
      <p class="small muted">Different top universities reuse symbols like <code>H</code>, <code>L</code>, and <code>N</code> differently. Keep this translation table handy when switching lectures:</p>
      <div class="table-wrap">
        <table class="assumptions-table">
          <thead><tr><th>Concept</th><th>Stanford CS336</th><th>DeepMind Scaling Book</th><th>PKU / Tsinghua</th><th>DeepSeek</th><th>Pitfall / Note</th></tr></thead>
          <tbody>${rosettaRows}</tbody>
        </table>
      </div>
    </details>
    <details class="panel prep">
      <summary>Unified Codebase &amp; Cloud Compute Guide (<code>lmse-lab/</code>)</summary>
      <p><strong>Weeks 1–7 &amp; 12:</strong> Runs comfortably on 1× 24GB GPU (RTX 3090/4090) for 5M–120M models, IsoFLOPs scaling, μP Coordinate Checks, TopK SAEs, and PagedKV/AWQ/SpecDec. <strong>Weeks 8–11 &amp; 13–23:</strong> Rent cloud 1× A100/H100 (plus a 2-hour 2–4× GPU burst in W10–W11) for Triton FlashAttention Fwd+Bwd, FSDP/TP, and Qwen-1.5B/3B GRPO/Agent RL (~$150–$300 total). Use <code>lmse-lab/scripts/</code> to generate deterministic synthetic datasets in seconds.</p>
    </details>`;
}

function pipelineView() {
  return page('Unified Practice Pipeline (2 Acts + 1 Bridge)', 'Zero throwaway code and zero dependency inversions inside lmse-lab/. Every artifact flows directly into downstream sessions.') +
    `<div class="pipeline-stack">
      ${PIPELINE_ACTS.map(act => `
        <section class="panel pipeline-act ${esc(act.id)}">
          <div class="act-header">
            <span class="act-badge ${esc(act.id)}">${esc(act.badge)}</span>
            <h2>${esc(act.title)}</h2>
            <p class="small">${esc(act.description)}</p>
          </div>
          <div class="node-grid">
            ${act.nodes.map(n => `
              <div class="pipe-node">
                <div class="pipe-node-top">
                  <span class="label">Week ${label(n.week)}</span>
                  <div class="pipe-links">${n.sessions.map(sid => `<a class="mini-pill" href="#lesson/${sid}">S${label(sid)}</a>`).join('')}</div>
                </div>
                <strong>${esc(n.label)}</strong>
                <code>${esc(n.module)}</code>
                <p class="small">${esc(n.detail)}</p>
              </div>
            `).join('')}
          </div>
        </section>
      `).join('')}
    </div>
    <section class="spaced">
      <div class="section-head"><h2>3 Qualifying Gates (Mandatory Exit Audits)</h2></div>
      <div class="gate-stack">
        ${(typeof QUALIFYING_GATES !== 'undefined' ? QUALIFYING_GATES : []).map(gateCard).join('')}
      </div>
    </section>
    <section class="spaced">
      <div class="section-head"><h2>3 Persistent Evaluation Harnesses (<code>lmse/eval/</code>)</h2></div>
      <div class="resources">
        ${EVAL_SUITES.map(e => `
          <div class="panel eval-card">
            <span class="label">${esc(e.weeks)}</span>
            <h3>${esc(e.title)}</h3>
            <code>${esc(e.modulePath)}</code>
            <ul class="compact">${e.metrics.map(m => `<li>${esc(m)}</li>`).join('')}</ul>
            <p class="small muted lead"><strong>Core Invariant:</strong> ${esc(e.invariant)}</p>
          </div>
        `).join('')}
      </div>
    </section>`;
}

function lessonView(l) {
  const completed = !!data.done[l.id];
  const pillar = PILLARS.find(p => p.id === l.pillar);
  const isBuild = l.sessionType === 'Foundation Build';
  return `<a class="textlink back" href="#road/${l.week}">Curriculum / Week ${l.week} (${esc(l.act)})</a>
    <div class="pagehead">
      <div class="week-top">${pillarBadge(l.pillar)} <span class="type-badge ${isBuild ? 'build' : 'research'}">${esc(l.sessionType)}</span> <span class="label">Session ${label(l.id)} / 40 · ${l.coreHours}h Core (+${l.honorsHours}h Honors)</span></div>
      <h1>${esc(l.title)}</h1>
      <p>Week ${l.week} of 24: ${esc(l.weekTitle)}</p>
    </div>
    <div class="lesson-layout">
      <article class="lesson-card" style="--pcol:${pillar ? pillar.color : '#5954d6'}">
        ${learningPath(l)}
        <section class="notes-section">
          <h2><label for="notes">Lab &amp; Research Notebook</label></h2>
          <p class="small muted">Record your derivations, unit-test parity numbers, ablation hypotheses, and failure cases.</p>
          <textarea id="notes" data-note="${l.id}" placeholder="Pre-registered hypothesis, measured BPB/accuracy, failure cases, and v2 idea…">${esc(data.notes[l.id])}</textarea>
          <small class="muted">Auto-saved locally in this browser.</small>
          <div class="actions">
            <button type="button" class="btn primary" id="done" data-id="${l.id}" aria-pressed="${completed}">${completed ? 'Session Completed · Undo' : 'Mark Session Complete'}</button>
          </div>
        </section>
      </article>
      ${seminarSidebar(l)}
    </div>
    <div class="study-nav">
      ${l.id > 1 ? btn('lesson/' + (l.id - 1), '← Session ' + label(l.id - 1)) : '<span></span>'}
      ${l.id < lessons.length ? btn('lesson/' + (l.id + 1), 'Session ' + label(l.id + 1) + ' →') : btn('progress', 'View Progress & Backup')}
    </div>`;
}

function frontierView() {
  const dossiers = allDossiers();
  const cats = ['All Categories', ...new Set(dossiers.map(d => d.category))];
  return page('Frontier Radar · System & Mechanism Autopsies (Late 2026)', 'Dissect how 2024–2026 frontier models align math, data, RL, and hardware — updated through December 2026 with verified arXiv technical reports, plus a local form to log new preprints.') +
    `<div class="filters">
      <input id="frontierquery" type="search" aria-label="Search dossiers" placeholder="Search model, org, or mechanism (e.g. Engram, mHC, KDA, LatentMoE, NVFP4, GSPO, DSA, LLaDA 2.0)…">
      <select id="frontiercat" aria-label="Filter by category">${cats.map(c => `<option>${esc(c)}</option>`).join('')}</select>
    </div>
    <div id="frontierlist" class="resources"></div>
    <details class="panel spaced" id="new-dossier-box">
      <summary>+ Log New Frontier Autopsy Dossier (saved locally)</summary>
      <form id="custom-dossier-form" class="dossier-form">
        <div class="form-grid">
          <label>Model / Mechanism Name *<input required name="name" placeholder="e.g. DeepSeek-V4 / Test-Time Diffusion"></label>
          <label>Organization<input name="org" placeholder="e.g. DeepSeek-AI / Stanford"></label>
          <label>Year<input name="year" type="number" value="2026"></label>
          <label>Category<input name="category" placeholder="e.g. Reasoning & RLVR"></label>
        </div>
        <label>Paper / Report URL<input name="url" type="url" placeholder="https://arxiv.org/abs/..."></label>
        <label>Core Summary *<textarea required name="summary" rows="2" placeholder="One-paragraph hardware–algorithm thesis…"></textarea></label>
        <label>Architecture Diff (one bullet per line)<textarea name="architectureDiff" rows="3" placeholder="e.g. Hybrid 3:1 DeltaNet + MLA…"></textarea></label>
        <label>Co-Design Bottleneck Solved<textarea name="coDesignBottleneck" rows="2" placeholder="Which memory/comm/RL bottleneck did this attack?"></textarea></label>
        <label>Data &amp; Post-Training Recipe<textarea name="dataAndRlRecipe" rows="2"></textarea></label>
        <label>Quantitative Audit (one bullet per line)<textarea name="quantitativeAudit" rows="2" placeholder="Active params, KV bytes/tok, MFU, benchmark scores…"></textarea></label>
        <label>Open Research Gaps (one per line)<textarea name="openGaps" rows="2" placeholder="What assumption still breaks or lacks ablations?"></textarea></label>
        <div class="actions"><button type="submit" class="btn primary">Save Autopsy Dossier</button></div>
      </form>
    </details>`;
}

function filterFrontier() {
  const qEl = document.querySelector('#frontierquery');
  const cEl = document.querySelector('#frontiercat');
  const out = document.querySelector('#frontierlist');
  if (!qEl || !cEl || !out) return;
  const q = qEl.value.trim().toLowerCase();
  const cat = cEl.value;
  const hits = allDossiers().filter(d => {
    const matchCat = cat === 'All Categories' || d.category === cat;
    const hay = [d.name, d.org, d.category, d.summary, ...(d.architectureDiff || []), ...(d.openGaps || [])].join(' ').toLowerCase();
    return matchCat && hay.includes(q);
  });
  out.innerHTML = hits.map(d => `
    <a class="resource dossier-card" href="#frontier/${esc(d.id)}">
      <span class="mini-ico">${ico('radar')}</span>
      <div>
        <small>${esc(d.org)} · ${d.year} · ${esc(d.category)}${d.custom ? ' · Custom' : ''}</small>
        <b>${esc(d.name)}</b>
        <small>${esc(d.summary.slice(0, 120))}…</small>
      </div>
      <span class="end">${ico('chev')}</span>
    </a>
  `).join('') || '<p class="empty">No dossiers match this filter.</p>';
}

function dossierView(d) {
  const isCustom = !!d.custom;
  const linked = (d.linkedSessions || []).map(sid => {
    const s = lessons.find(x => x.id === sid);
    return s ? `<a class="mini-pill" href="#lesson/${s.id}">S${label(s.id)} · ${esc(s.title)}</a>` : '';
  }).join('');

  return `<a class="back textlink" href="#frontier">Frontier Radar</a>
    <div class="pagehead">
      <span class="label">${esc(d.org)} · ${d.year} · ${esc(d.category)}</span>
      <h1>${esc(d.name)}</h1>
      <p>${esc(d.summary)}</p>
    </div>
    <section class="lesson-card">
      ${d.url ? `<div class="actions" style="margin-top:0;margin-bottom:18px"><a class="btn primary" href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">Open Technical Report / Paper ${ico('ext')}</a>${isCustom ? `<button type="button" class="btn" id="delete-dossier" data-id="${esc(d.id)}">Delete Custom Dossier</button>` : ''}</div>` : (isCustom ? `<div class="actions" style="margin-top:0;margin-bottom:18px"><button type="button" class="btn" id="delete-dossier" data-id="${esc(d.id)}">Delete Custom Dossier</button></div>` : '')}

      <h2>1. Architecture Deltas vs Standard Transformer</h2>
      <ul class="compact">${(d.architectureDiff || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>

      <h2>2. Systems–Algorithm Co-Design Bottleneck</h2>
      <div class="callout neutral"><p>${esc(d.coDesignBottleneck)}</p></div>

      <h2>3. Data &amp; Post-Training / RL Recipe</h2>
      <p>${esc(d.dataAndRlRecipe)}</p>

      <h2>4. Quantitative Back-of-the-Envelope Audit</h2>
      <ul class="compact">${(d.quantitativeAudit || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>

      <h2>5. Active Open Research Gaps</h2>
      <div class="callout warn"><ul class="compact">${(d.openGaps || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>

      ${linked ? `<h2>Linked Curriculum Sessions</h2><div class="chip-row">${linked}</div>` : ''}

      <h2><label for="dossier-note">My Autopsy &amp; Replication Notes</label></h2>
      <textarea id="dossier-note" data-dnote="${esc(d.id)}" placeholder="Back-of-the-envelope calculations, undisclosed hyperparameters, or micro-hypothesis to test in lmse-lab/…">${esc(data.dossierNotes[d.id])}</textarea>
    </section>`;
}

function researchView() {
  return page('Research & Peer-Review Workbench', 'Audit foundational and 2024–2026 frontier papers with structured ICLR/NeurIPS critique forms.') +
    `<div class="filters">
      <input id="paperquery" type="search" aria-label="Search papers" placeholder="Search title, authors, claim, or year…">
      <select id="papertier" aria-label="Paper tier">
        <option value="all">All tiers (${PAPERS.length})</option>
        <option value="Foundational">Foundational</option>
        <option value="Frontier">Frontier (2023–2026)</option>
      </select>
      <select id="paperfilter" aria-label="Review status">
        <option value="all">All status</option>
        <option value="unread">Unreviewed</option>
        <option value="read">Reviewed</option>
      </select>
    </div>
    <div id="paperlist" class="resources"></div>`;
}

function filterPapers() {
  const qEl = document.querySelector('#paperquery');
  const tEl = document.querySelector('#papertier');
  const sEl = document.querySelector('#paperfilter');
  const out = document.querySelector('#paperlist');
  if (!qEl || !tEl || !sEl || !out) return;
  const q = qEl.value.trim().toLowerCase();
  const tier = tEl.value;
  const status = sEl.value;

  const list = PAPERS.filter(p => {
    const hay = [p.title, p.authors, p.venue, p.coreClaim, p.year].join(' ').toLowerCase();
    const okQ = hay.includes(q);
    const okTier = tier === 'all' || p.tier === tier;
    const isRead = !!data.read[p.id];
    const okStatus = status === 'all' || (status === 'read' ? isRead : !isRead);
    return okQ && okTier && okStatus;
  });

  out.innerHTML = list.map(p => {
    const rev = data.reviews[p.id];
    const scoreStr = rev && rev.soundness ? ` · Soundness ${rev.soundness}/5` : '';
    return `<a class="resource" href="#paper/${esc(p.id)}">
      <span class="mini-ico">${ico(data.read[p.id] ? 'check' : 'flask')}</span>
      <div>
        <small><span class="tier-inline ${p.tier === 'Frontier' ? 'frontier' : ''}">${esc(p.tier)}</span> · W${sessionWeek(p.session)} / S${label(p.session)} · ${esc(p.venue)} ${p.year}${scoreStr}</small>
        <b>${esc(p.title)}</b>
        <small>${esc(p.authors)} — ${data.read[p.id] ? 'Reviewed' : 'Open Review Workbench'}</small>
      </div>
    </a>`;
  }).join('') || '<p class="empty">No papers match this filter.</p>';
}

function paperView(p) {
  const rev = data.reviews[p.id] || {};
  const reviewed = !!data.read[p.id];
  const guides = [];
  if (typeof SESSION_DEEP !== 'undefined') {
    for (const s of lessons) {
      const d = SESSION_DEEP[s.id];
      const g = d && d.stage3 && d.stage3.paperGuides && d.stage3.paperGuides[p.id];
      if (g) guides.push({ sid: s.id, title: s.title, guide: g });
    }
  }
  return `<a class="back textlink" href="#research">Research &amp; Critique</a>
    <div class="pagehead">
      <span class="label">${esc(p.tier)} · Week ${sessionWeek(p.session)} · Session ${label(p.session)} · ${esc(p.venue)} ${p.year}</span>
      <h1 lang="en">${esc(p.title)}</h1>
      <p>${esc(p.authors)}</p>
    </div>
    <section class="lesson-card">
      <h2>Central Claim</h2>
      <p>${esc(p.coreClaim)}</p>
      <div class="actions">
        <a class="btn primary" target="_blank" rel="noopener noreferrer" href="${esc(p.url)}">Read Original Paper ${ico('ext')}</a>
        ${btn('lesson/' + p.session, 'Open Session ' + label(p.session))}
      </div>

      ${guides.length ? `<h2>Section-by-Section Reading Map</h2>${guides.map(item => `<div class="callout accent"><strong>Session ${label(item.sid)} · ${esc(item.title)}</strong><p>${esc(item.guide)}</p></div>`).join('')}` : ''}

      <h2>Adversarial Reading Prompt</h2>
      <div class="callout neutral"><p>${esc(p.readingQuestion)}</p></div>

      <h2>Controlled Reproduction / Verification Trial</h2>
      <p>${esc(p.reproTrial)}</p>

      <h2>ICLR / NeurIPS Structured Peer-Review Form</h2>
      <div class="review-grid">
        <label>Strongest Evidence &amp; Theoretical Soundness
          <textarea data-review="${esc(p.id)}:evidence" rows="3" placeholder="Which derivation or controlled ablation genuinely proves the central claim?">${esc(rev.evidence)}</textarea>
        </label>
        <label>Hidden Assumptions &amp; Threats to Validity (Reviewer #2)
          <textarea data-review="${esc(p.id)}:weaknesses" rows="3" placeholder="Which baselines were untuned, which confounds remain, or where does scaling break?">${esc(rev.weaknesses)}</textarea>
        </label>
        <label>Missing Ablations / Controls Needed
          <textarea data-review="${esc(p.id)}:ablations" rows="2" placeholder="What single control experiment would falsify or isolate the mechanism?">${esc(rev.ablations)}</textarea>
        </label>
        <label>Replication &amp; Follow-up Notes (in <code>lmse-lab/</code>)
          <textarea data-review="${esc(p.id)}:reproNotes" rows="2" placeholder="Measured parity, failure modes, or micro-hypothesis spawned…">${esc(rev.reproNotes)}</textarea>
        </label>
      </div>
      <div class="review-scores">
        <label>Soundness (1–5)
          <select data-review="${esc(p.id)}:soundness">
            ${['', '1 · Major flaws', '2 · Borderline weak', '3 · Fair / Minor gaps', '4 · Good / Rigorous', '5 · Exemplary'].map((opt, idx) => `<option value="${idx || ''}" ${String(rev.soundness || '') === String(idx || '') ? 'selected' : ''}>${opt || 'Select score…'}</option>`).join('')}
          </select>
        </label>
        <label>Reviewer Confidence (1–5)
          <select data-review="${esc(p.id)}:confidence">
            ${['', '1 · Educated guess', '2 · Willing to defend', '3 · Fairly confident', '4 · Confident', '5 · Expert / Replicated'].map((opt, idx) => `<option value="${idx || ''}" ${String(rev.confidence || '') === String(idx || '') ? 'selected' : ''}>${opt || 'Select confidence…'}</option>`).join('')}
          </select>
        </label>
      </div>
      <div class="actions">
        <button type="button" class="btn primary" id="read" data-id="${esc(p.id)}" aria-pressed="${reviewed}">${reviewed ? 'Reviewed · Undo' : 'Mark Paper Reviewed'}</button>
      </div>
    </section>`;
}

function libraryView() {
  const kinds = ['All types', 'Slide PDF', 'Video', 'Monograph', 'Codebase', 'Assignment', 'Course', 'Tech Report', 'Docs'];
  return page('Curated Deep-Dive Resource Library', 'Direct university slide PDFs, CS336 lecture videos, systems monographs (JAX Scaling Book, HF Ultra-Scale Playbook, Anthropic Circuits), assignments, and production open-source repositories attached across all 40 sessions.') +
    `<div class="filters">
      <input id="query" type="search" aria-label="Search resources" placeholder="Search PKU slides, Stanford CS336, JAX Scaling Book, FlashAttention, verl, DeltaNet…">
      <select id="kind" aria-label="Resource type">${kinds.map(x => `<option>${x}</option>`).join('')}</select>
    </div>
    <div class="resources" id="matches"></div>`;
}

function collectAllCatalogResources() {
  const merged = new Map();
  const addEntry = (key, val) => {
    if (!val || !val.url) return;
    if (!merged.has(val.url)) {
      merged.set(val.url, { keys: [key], name: val.name, url: val.url, kind: val.kind, usedIn: new Set() });
    } else {
      merged.get(val.url).keys.push(key);
    }
  };
  if (typeof DEEP_RESOURCES !== 'undefined') {
    for (const [k, v] of Object.entries(DEEP_RESOURCES)) addEntry(k, v);
  }
  for (const [k, v] of Object.entries(UNIVERSITY)) addEntry(k, v);

  const keyToEntry = new Map();
  for (const entry of merged.values()) {
    for (const k of entry.keys) keyToEntry.set(k, entry);
  }

  for (const l of lessons) {
    for (const ref of (l.research.sourceRefs || [])) {
      const e = keyToEntry.get(ref.key);
      if (e) e.usedIn.add(l.id);
    }
    const deep = typeof SESSION_DEEP !== 'undefined' ? SESSION_DEEP[l.id] : null;
    if (deep) {
      for (let st = 1; st <= 7; st++) {
        const block = deep['stage' + st];
        if (block && Array.isArray(block.resources)) {
          for (const item of block.resources) {
            const e = keyToEntry.get(item.ref);
            if (e) e.usedIn.add(l.id);
          }
        }
      }
    }
  }
  return [...merged.values()].map(e => ({ ...e, usedIn: [...e.usedIn].sort((a, b) => a - b) }));
}

function filterLib() {
  const qEl = document.querySelector('#query');
  const kEl = document.querySelector('#kind');
  const out = document.querySelector('#matches');
  if (!qEl || !kEl || !out) return;
  const q = qEl.value.toLowerCase();
  const kind = kEl.value;

  const entries = collectAllCatalogResources();
  const hits = entries.filter(r => (kind === 'All types' || r.kind === kind) && (r.name.toLowerCase().includes(q) || r.kind.toLowerCase().includes(q)));
  out.innerHTML = hits.map(r => {
    const sessStr = r.usedIn.length ? 'Used in S' + r.usedIn.slice(0, 8).map(label).join(', S') + (r.usedIn.length > 8 ? ` (+${r.usedIn.length - 8} more)` : '') : 'Reference';
    return `
    <a class="resource" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">
      <span class="mini-ico">${ico(r.kind === 'Video' ? 'play' : 'file')}</span>
      <div>
        <span class="kind-badge kind-${kindSlug(r.kind)}" style="margin-left:0;margin-bottom:4px">${esc(r.kind)}</span>
        <b>${esc(r.name)}</b>
        <small>${esc(sessStr)} · ${esc(new URL(r.url).hostname.replace(/^www\./, ''))}</small>
      </div>
      <span class="end">${ico('ext')}</span>
    </a>`;
  }).join('') || '<p class="empty">No resources match this search.</p>';
}

function buildResearchNotebookMarkdown() {
  const today = new Date().toISOString().slice(0, 10);
  const gatesPassed = (typeof QUALIFYING_GATES !== 'undefined' ? QUALIFYING_GATES : []).filter(g => data.gates && data.gates[g.id]).length;
  const revPapers = PAPERS.filter(p => data.read[p.id] || (data.reviews[p.id] && Object.values(data.reviews[p.id]).some(Boolean)));
  const lines = [
    `# LMSE Research Notebook (${today})`,
    '',
    `- **Sessions Completed:** ${count()} / ${lessons.length}`,
    `- **7-Stage Milestones:** ${totalStagesDone()} / ${lessons.length * 7}`,
    `- **Qualifying Gates Passed:** ${gatesPassed} / ${(typeof QUALIFYING_GATES !== 'undefined' ? QUALIFYING_GATES.length : 3)}`,
    `- **Papers Audited:** ${PAPERS.filter(p => data.read[p.id]).length} / ${PAPERS.length}`,
    `- **Custom Frontier Dossiers:** ${data.customDossiers.length}`,
    '',
    '## Qualifying Gates',
    ''
  ];
  for (const g of (typeof QUALIFYING_GATES !== 'undefined' ? QUALIFYING_GATES : [])) {
    const ok = !!(data.gates && data.gates[g.id]);
    lines.push(`- [${ok ? 'x' : ' '}] **${g.code} — ${g.title}** (\`${g.targetArtifact}\`)`);
  }
  lines.push('', '## Session Lab Notes & Progress', '');
  const activeSessions = lessons.filter(l => data.done[l.id] || stageDoneCount(l.id) > 0 || (data.notes[l.id] && data.notes[l.id].trim()));
  if (!activeSessions.length) {
    lines.push('_No session notes recorded yet._');
  } else {
    for (const l of activeSessions) {
      lines.push(`### S${label(l.id)} (Week ${l.week}) — ${l.title}`);
      lines.push(`- Status: ${data.done[l.id] ? 'Completed' : 'In Progress'} (${stageDoneCount(l.id)}/7 stages) | Artifact: \`${l.artifactOut}\``);
      if (data.notes[l.id] && data.notes[l.id].trim()) {
        lines.push('', data.notes[l.id].trim());
      }
      lines.push('');
    }
  }
  lines.push('## ICLR / NeurIPS Paper Reviews', '');
  if (!revPapers.length) {
    lines.push('_No paper reviews recorded yet._');
  } else {
    for (const p of revPapers) {
      const r = data.reviews[p.id] || {};
      lines.push(`### ${p.title} (${p.venue} ${p.year})`);
      lines.push(`- Status: ${data.read[p.id] ? 'Reviewed' : 'Draft'} | Soundness: ${r.soundness || 'N/A'}/5 | Confidence: ${r.confidence || 'N/A'}/5 | URL: ${p.url}`);
      if (r.evidence) lines.push(`- **Strongest Evidence:** ${r.evidence.trim()}`);
      if (r.weaknesses) lines.push(`- **Weaknesses / Threats to Validity:** ${r.weaknesses.trim()}`);
      if (r.ablations) lines.push(`- **Missing Ablations:** ${r.ablations.trim()}`);
      if (r.reproNotes) lines.push(`- **Replication Notes:** ${r.reproNotes.trim()}`);
      lines.push('');
    }
  }
  lines.push('## Frontier Radar Autopsy Notes', '');
  const annotatedDossiers = allDossiers().filter(d => d.custom || (data.dossierNotes[d.id] && data.dossierNotes[d.id].trim()));
  if (!annotatedDossiers.length) {
    lines.push('_No Frontier Radar autopsy notes recorded yet._');
  } else {
    for (const d of annotatedDossiers) {
      lines.push(`### ${d.name} (${d.org}, ${d.year})`);
      if (d.url) lines.push(`- Source: ${d.url}`);
      lines.push(`- Summary: ${d.summary}`);
      if (data.dossierNotes[d.id] && data.dossierNotes[d.id].trim()) {
        lines.push('', data.dossierNotes[d.id].trim());
      }
      lines.push('');
    }
  }
  return lines.join('\n');
}

function progressView() {
  const revCount = PAPERS.filter(p => data.read[p.id]).length;
  const stDone = totalStagesDone();
  const gatesDone = (typeof QUALIFYING_GATES !== 'undefined' ? QUALIFYING_GATES : []).filter(g => data.gates && data.gates[g.id]).length;
  return page('Mastery Progress, Research Notebook & Backup', 'All session states, 7-stage checkoffs, 3 Qualifying Gates, lab notes, ICLR paper reviews, and custom Frontier dossiers live locally. Export full JSON backups or a clean Markdown Research Notebook.') +
    `<div class="panel">
      <div class="stats-row">
        <div>
          <span class="label">Sessions Complete</span>
          <div class="stats"><b class="big">${count()}</b><span class="muted">/ 40</span></div>
        </div>
        <div>
          <span class="label">7-Stage Milestones</span>
          <div class="stats"><b class="big">${stDone}</b><span class="muted">/ 280</span></div>
        </div>
        <div>
          <span class="label">Qualifying Gates</span>
          <div class="stats"><b class="big">${gatesDone}</b><span class="muted">/ 3</span></div>
        </div>
        <div>
          <span class="label">Papers Audited</span>
          <div class="stats"><b class="big">${revCount}</b><span class="muted">/ ${PAPERS.length}</span></div>
        </div>
      </div>
      ${meter(stDone, 280)}
      <div class="actions">
        <button type="button" class="btn primary" id="export-md">Export Research Notebook (.md)</button>
        <button type="button" class="btn" id="export-json">Export Backup JSON</button>
        <label class="btn" style="cursor:pointer">Import Backup JSON<input type="file" id="import-json" accept="application/json" hidden></label>
      </div>
    </div>

    <div class="panel spaced">
      <h2>External Adversarial Reviewer #2 Prompt</h2>
      <p class="small muted">Avoid self-review confirmation bias: copy this strict ICLR/NeurIPS audit prompt and paste it alongside your raw experiment JSONL logs and seed tables into a fresh LLM or peer review thread.</p>
      <pre class="reviewer-pre"><code>${esc(typeof EXTERNAL_REVIEWER_PROMPT !== 'undefined' ? EXTERNAL_REVIEWER_PROMPT : '')}</code></pre>
      <div class="actions">
        <button type="button" class="btn primary" data-copy-reviewer="1">Copy Reviewer #2 Prompt</button>
      </div>
    </div>

    <div class="panel spaced">
      <h2>Progress by Pillar &amp; Week</h2>
      <div class="progresslist">
        ${PILLARS.map(p => {
          const pSess = lessons.filter(l => l.pillar === p.id);
          const pDone = pSess.filter(l => data.done[l.id]).length;
          const pSt = pSess.reduce((a, l) => a + stageDoneCount(l.id), 0);
          return `<a class="progressline" href="#road/p${p.id}">
            <span>${pillarBadge(p.id)} ${esc(p.title)}</span>
            ${meter(pSt, pSess.length * 7)}
            <span>${pDone}/${pSess.length} (${pSt}/${pSess.length * 7})</span>
          </a>`;
        }).join('')}
      </div>
    </div>`;
}

function render(reset = true) {
  const [route = 'home', val] = location.hash.slice(1).split('/');
  const l = lessons.find(x => x.id === Number(val));
  const p = PAPERS.find(x => x.id === val);
  const d = allDossiers().find(x => x.id === val);
  let tab = route || 'home';

  if (tab === 'lesson' && l) {
    main.innerHTML = lessonView(l);
    data.last = l.id;
    save();
    tab = 'road';
  } else if (tab === 'paper' && p) {
    main.innerHTML = paperView(p);
    tab = 'research';
  } else if (tab === 'frontier' && d) {
    main.innerHTML = dossierView(d);
    tab = 'frontier';
  } else if (tab === 'frontier') {
    main.innerHTML = frontierView();
    filterFrontier();
  } else if (tab === 'pipeline') {
    main.innerHTML = pipelineView();
  } else if (tab === 'road') {
    main.innerHTML = roadmap(val);
  } else if (tab === 'library') {
    main.innerHTML = libraryView();
    filterLib();
  } else if (tab === 'research') {
    main.innerHTML = researchView();
    filterPapers();
  } else if (tab === 'progress') {
    main.innerHTML = progressView();
  } else {
    tab = 'home';
    main.innerHTML = home();
    art();
  }

  renderMath(main);
  const navEntry = navs.find(n => n[0] === tab) || navs[0];
  document.querySelector('#crumb').textContent = navEntry[1];
  document.title = (main.querySelector('h1')?.textContent || navEntry[1]) + ' · LMSE';
  document.querySelector('#nav').innerHTML = navs.map(([k, n, icon]) => `<a href="#${k}" ${tab === k ? 'class="active" aria-current="page"' : ''}>${ico(icon)}${n}</a>`).join('');

  if (reset) {
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
  warn();
}

function art() {
  const c = document.querySelector('#mesh');
  if (!c) return;
  const paint = () => {
    if (!c.isConnected) return;
    const w = c.clientWidth, h = c.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = w * dpr; c.height = h * dpr;
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    const dx = Math.min(w / 25, h / 19), dy = dx * 0.43;
    const ox = w * 0.49, oy = h * 0.14;
    const point = (i, j, k) => [ox + (i - j) * dx, oy + (i + j) * dy + k * h * 0.18];
    for (let k = 2; k >= 0; k--) {
      for (let i = 0; i < 9; i++) {
        for (let j = 0; j < 9; j++) {
          const z = (Math.sin(i * 0.74 + j * 0.49 + k * 1.3) + 1) / 2;
          ctx.beginPath();
          [point(i, j, k), point(i + 1, j, k), point(i + 1, j + 1, k), point(i, j + 1, k)].forEach(([x, y], a) => a ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
          ctx.closePath();
          ctx.fillStyle = `rgba(${Math.round(58 + z * 75)},${Math.round(168 + z * 42)},${Math.round(176 + z * 38)},${0.24 + z * 0.44})`;
          ctx.fill();
          ctx.strokeStyle = 'rgba(185,238,240,.52)';
          ctx.lineWidth = 0.65;
          ctx.stroke();
        }
      }
    }
  };
  paint();
  if (window.ResizeObserver) {
    const ob = new ResizeObserver(() => (c.isConnected ? paint() : ob.disconnect()));
    ob.observe(c);
  }
}

window.addEventListener('hashchange', () => render(true));
window.addEventListener('load', () => renderMath(main));

main.addEventListener('input', e => {
  const el = e.target;
  if (el.id === 'roadquery') {
    activeRoadQuery = el.value;
    const list = document.querySelector('#roadlist');
    if (list) list.innerHTML = renderRoadWeeks(Number(list.dataset.openWeek) || nextSession().week);
    return;
  }
  if (el.id === 'query') filterLib();
  if (el.id === 'paperquery') filterPapers();
  if (el.id === 'frontierquery') filterFrontier();
  if (el.dataset.note) {
    data.notes[el.dataset.note] = el.value;
    save();
  }
  if (el.dataset.dnote) {
    data.dossierNotes[el.dataset.dnote] = el.value;
    save();
  }
  if (el.dataset.review) {
    const [pid, field] = el.dataset.review.split(':');
    data.reviews[pid] = data.reviews[pid] || {};
    data.reviews[pid][field] = el.value;
    save();
  }
});

main.addEventListener('change', e => {
  const el = e.target;
  if (el.id === 'kind') filterLib();
  if (el.id === 'papertier' || el.id === 'paperfilter') filterPapers();
  if (el.id === 'frontiercat') filterFrontier();
  if (el.dataset.review) {
    const [pid, field] = el.dataset.review.split(':');
    data.reviews[pid] = data.reviews[pid] || {};
    data.reviews[pid][field] = el.value;
    save();
  }
  if (el.id === 'import-json' && el.files && el.files[0]) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || '{}'));
        if (!parsed || typeof parsed !== 'object') throw new Error('Invalid');
        for (const k of ['done', 'stages', 'gates', 'notes', 'read', 'reviews', 'dossierNotes']) {
          if (parsed[k] && typeof parsed[k] === 'object') data[k] = parsed[k];
        }
        if (Array.isArray(parsed.customDossiers)) data.customDossiers = parsed.customDossiers;
        if (typeof parsed.last === 'number') data.last = parsed.last;
        save();
        render(false);
        document.querySelector('#status').textContent = 'Backup imported';
      } catch {
        alert('Invalid backup JSON file.');
      }
    };
    reader.readAsText(el.files[0]);
  }
});

main.addEventListener('submit', e => {
  if (e.target.id !== 'custom-dossier-form') return;
  e.preventDefault();
  const fd = new FormData(e.target);
  const splitLines = v => String(v || '').split('\n').map(s => s.trim()).filter(Boolean);
  const name = String(fd.get('name') || '').trim();
  if (!name) return;
  const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'custom';
  const id = `${slug}-${Date.now().toString(36)}`;
  data.customDossiers.push({
    id,
    custom: true,
    name,
    org: String(fd.get('org') || 'Independent / Preprint').trim(),
    year: Number(fd.get('year')) || 2026,
    category: String(fd.get('category') || 'Frontier Research').trim(),
    url: String(fd.get('url') || '').trim(),
    summary: String(fd.get('summary') || '').trim(),
    architectureDiff: splitLines(fd.get('architectureDiff')),
    coDesignBottleneck: String(fd.get('coDesignBottleneck') || '').trim(),
    dataAndRlRecipe: String(fd.get('dataAndRlRecipe') || '').trim(),
    quantitativeAudit: splitLines(fd.get('quantitativeAudit')),
    openGaps: splitLines(fd.get('openGaps')),
    linkedSessions: []
  });
  save();
  location.hash = `#frontier/${id}`;
});

main.addEventListener('click', event => {
  const ytBtn = event.target.closest('[data-yt-src]');
  if (ytBtn) {
    const slot = document.getElementById(ytBtn.dataset.slot);
    if (slot) {
      const open = !slot.hidden;
      if (open) {
        slot.hidden = true;
        slot.innerHTML = '';
        ytBtn.innerHTML = `${ico('play')} Watch Lecture Inline`;
      } else {
        slot.hidden = false;
        slot.innerHTML = `<iframe src="${esc(ytBtn.dataset.ytSrc)}" title="Official University Lecture" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>`;
        ytBtn.textContent = 'Hide Inline Player';
      }
    }
    return;
  }

  const uFilterBtn = event.target.closest('[data-ufilter]');
  if (uFilterBtn) {
    activeUniFilter = uFilterBtn.dataset.ufilter;
    const y = window.scrollY;
    render(false);
    window.scrollTo(0, y);
    return;
  }

  const depthBtn = event.target.closest('[data-depth]');
  if (depthBtn) {
    data.depthMode = depthBtn.dataset.depth === 'expanded' ? 'expanded' : 'university';
    save();
    const y = window.scrollY;
    render(false);
    window.scrollTo(0, y);
    return;
  }

  const stageBtn = event.target.closest('[data-stage]');
  if (stageBtn) {
    const [sid, stNum] = stageBtn.dataset.stage.split(':');
    data.stages[sid] = data.stages[sid] || {};
    data.stages[sid][stNum] = !data.stages[sid][stNum];
    save();
    const y = window.scrollY;
    render(false);
    window.scrollTo(0, y);
    return;
  }

  const jumpBtn = event.target.closest('[data-jump]');
  if (jumpBtn) {
    const target = document.getElementById(jumpBtn.dataset.jump);
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }

  const pFilterBtn = event.target.closest('[data-pfilter]');
  if (pFilterBtn) {
    const val = pFilterBtn.dataset.pfilter;
    activePillarFilter = val === 'all' ? 'all' : Number(val);
    const y = window.scrollY;
    render(false);
    window.scrollTo(0, y);
    return;
  }

  const delBtn = event.target.closest('#delete-dossier');
  if (delBtn) {
    const id = delBtn.dataset.id;
    data.customDossiers = data.customDossiers.filter(x => x.id !== id);
    save();
    location.hash = '#frontier';
    return;
  }

  const gateBtn = event.target.closest('[data-gate]');
  if (gateBtn) {
    const gid = gateBtn.dataset.gate;
    data.gates = data.gates || {};
    data.gates[gid] = !data.gates[gid];
    save();
    const y = window.scrollY;
    render(false);
    window.scrollTo(0, y);
    return;
  }

  const copyRevBtn = event.target.closest('[data-copy-reviewer]');
  if (copyRevBtn && typeof EXTERNAL_REVIEWER_PROMPT !== 'undefined') {
    const finish = () => {
      const orig = copyRevBtn.textContent;
      copyRevBtn.textContent = 'Copied Reviewer #2 Prompt ✓';
      setTimeout(() => { copyRevBtn.textContent = orig; }, 2200);
      const st = document.querySelector('#status');
      if (st) st.textContent = 'Reviewer #2 prompt copied to clipboard';
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(EXTERNAL_REVIEWER_PROMPT).then(finish).catch(finish);
    } else {
      finish();
    }
    return;
  }

  if (event.target.closest('#export-md')) {
    const md = buildResearchNotebookMarkdown();
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `lmse-research-notebook-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
    return;
  }

  if (event.target.closest('#export-json')) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `lmse-studio-backup-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    return;
  }

  const button = event.target.closest('#done,#read');
  if (!button) return;
  const isLesson = button.id === 'done';
  const group = isLesson ? data.done : data.read;
  const id = button.dataset.id;
  group[id] = !group[id];
  save();
  const y = window.scrollY;
  render(false);
  window.scrollTo(0, y);
  document.querySelector('#status').textContent = group[id] ? 'Marked complete' : 'Mark removed';
});

render(false);
