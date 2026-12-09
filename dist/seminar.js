PAPERS.push(...[
  {
    "id": "bengio",
    "title": "A Neural Probabilistic Language Model",
    "year": 2003,
    "week": 1,
    "lesson": 1,
    "topic": "Language modeling",
    "url": "https://jmlr.org/papers/v3/bengio03a.html",
    "question": "Read the introduction and model formulation. Which parameters let related contexts share evidence? Contrast that with counting the exact phrase “the sky is” in isolation.",
    "trial": "Why is the best probability of blue 0.75? What breaks if the model can see its target? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "bpe",
    "title": "Neural Machine Translation of Rare Words with Subword Units",
    "year": 2016,
    "week": 1,
    "lesson": 2,
    "topic": "Tokenization",
    "url": "https://arxiv.org/abs/1508.07909",
    "question": "Read the subword construction. Identify the initial units in the original method and explain what changes when you initialize with bytes.",
    "trial": "Can a tokenizer with fewer tokens have higher loss per token and still encode better? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "rope",
    "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding",
    "year": 2021,
    "week": 2,
    "lesson": 4,
    "topic": "Architecture",
    "url": "https://arxiv.org/abs/2104.09864",
    "question": "Trace the rotation matrix derivation. Identify where a cache implementation must supply absolute positions for the relative score to hold.",
    "trial": "Does the rotation identity guarantee identical predictions for a shifted passage? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "adam",
    "title": "Decoupled Weight Decay Regularization",
    "year": 2017,
    "week": 5,
    "lesson": 9,
    "topic": "Optimization",
    "url": "https://arxiv.org/abs/1711.05101",
    "question": "Follow the authors’ argument about equivalence under SGD. State exactly which step fails with adaptive preconditioning.",
    "trial": "If tokens are fixed and the batch doubles, what changes in decay? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "precision",
    "title": "Mixed Precision Training",
    "year": 2017,
    "week": 7,
    "lesson": 13,
    "topic": "Training systems",
    "url": "https://arxiv.org/abs/1710.03740",
    "question": "Identify why the authors keep higher-precision state. Explain how loss scaling addresses underflow and where overflow must be detected.",
    "trial": "Which memory term does activation checkpointing reduce? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "online",
    "title": "Online normalizer calculation for softmax",
    "year": 2018,
    "week": 8,
    "lesson": 15,
    "topic": "Training systems",
    "url": "https://arxiv.org/abs/1805.02867",
    "question": "Find the invariant preserved by each update. Extend the scalar normalizer to the vector numerator needed by attention.",
    "trial": "How should an entirely masked initial tile be handled? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "flash2",
    "title": "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
    "year": 2023,
    "week": 8,
    "lesson": 16,
    "topic": "Training systems",
    "url": "https://arxiv.org/abs/2307.08691",
    "question": "Look at how work is partitioned among warps. Predict which intermediate values need communicating in your proposed layout.",
    "trial": "Why does zero-padding keys change the result? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "ddp",
    "title": "PyTorch Distributed: Experiences on Accelerating Data Parallel Training",
    "year": 2020,
    "week": 9,
    "lesson": 18,
    "topic": "Training systems",
    "url": "https://arxiv.org/abs/2006.15704",
    "question": "Identify the trade-off behind gradient bucketing. When does waiting to fill a bucket expose communication on the critical path?",
    "trial": "What if two ranks have 2 and 8 valid tokens? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "sarathi",
    "title": "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills",
    "year": 2023,
    "week": 11,
    "lesson": 21,
    "topic": "Serving",
    "url": "https://arxiv.org/abs/2308.16369",
    "question": "Examine the motivation for chunking prefill. Identify one metric that could improve while another worsens.",
    "trial": "Can you select a fixed policy separately for each test trace? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  },
  {
    "id": "instruct",
    "title": "Training language models to follow instructions with human feedback",
    "year": 2022,
    "week": 12,
    "lesson": 24,
    "topic": "Post-training",
    "url": "https://arxiv.org/abs/2203.02155",
    "question": "In the supervised stage, trace the source of demonstration data. Which parts of the later human-feedback procedure lie outside your SFT comparison?",
    "trial": "What can go wrong if EOS is used as the padding ID? Write your prediction, test it against the worked example in the linked session, and record your evidence."
  }
]);

function courseSource(key, reading) {
  const [name,url] = UNIVERSITY[key];
  return `<div class="sourceLine"><a class="textlink" href="${url}" rel="noopener noreferrer" target="_blank">${esc(name)} ${ico('ext')}</a><p>${esc(reading)}</p></div>`;
}

function probabilityLab() {
  return `<section class="probability">
    <h3>Try it · Confidence versus accuracy</h3>
    <p>In four examples, three labels are blue and one is gray. Move the probability of blue. Locate the minimum loss before you reveal the derivation.</p>
    <label for="confidence">Predicted probability of blue <output id="prob">75%</output></label>
    <input id="confidence" type="range" min="1" max="99" value="75" step="1">
    <div class="live-results" aria-live="polite"></div>
    <p class="small">The model predicts the more probable class, with ties assigned to blue. The loss uses natural logs.</p>
  </section>`;
}

function updateProbability() {
  const slider = document.querySelector('#confidence');
  if (!slider) return;
  const q = slider.valueAsNumber / 100;
  const loss = -0.75 * Math.log(q) - 0.25 * Math.log1p(-q);
  document.querySelector('#prob').textContent = slider.value + '%';
  document.querySelector('.live-results').innerHTML = [
    ['Accuracy', q >= 0.5 ? '75%' : '25%'],
    ['Mean loss',loss.toFixed(3)],
    ['Perplexity',Math.exp(loss).toFixed(3)]
  ].map(([name,value])=>`<div><span>${name}</span><b>${value}</b></div>`).join('');
}
document.addEventListener('input',event=>{
  if(event.target.id==='confidence') updateProbability();
});

function learningPath(l) {
  const f = FOUNDATIONS[l.id-1];
  const [theory,reading,lab,task]=f.source;
  const paper = PAPERS.find(p=>p.id===f.ref);
  return `<div class="seminar">
    <div class="label">Theory · 90 min</div>
    <h2>${esc(f.title)}</h2>
    <p>${esc(f.start)}</p>
    ${courseSource(theory,reading)}
    <h3>Derivation and assumptions</h3>
    ${l.id===1?`<p>Begin with the definition of conditional probability, P(A,B) = P(A)P(B|A). Applying it repeatedly gives the chain rule for a sequence. This identity holds for any joint distribution. Choosing to keep only a short prefix is an extra modeling assumption.</p>`:''}
    <p>${esc(f.derive)}</p>
    <div class="equations">${esc(f.formula)}</div>
    ${l.id===1?`<p>Maximum likelihood selects parameters that give the observed sequence high probability. The logarithm preserves order and turns that product into a sum. Negating and averaging over N valid targets gives the loss above. This is cross-entropy with one-hot labels. In expectation over the true conditional distribution P, the loss under a model Q decomposes as H(P) + KL(P ‖ Q). The first term is irreducible uncertainty. The nonnegative second term measures the extra loss from a mismatched model.</p><p>To see why the extra loss is nonnegative, apply −ln u ≥ 1−u at u = Q(j)/P(j) for each positive-probability outcome. Multiply by P(j) and sum. With shared support the lower bound is Σ(P−Q) = 0. Equality requires matching probabilities. Assigning zero probability to an observed outcome gives infinite loss.</p>`:''}
    <h3>Worked example</h3><p>${esc(f.example)}</p>
    ${l.id===1?probabilityLab():''}
    <div class="testbox"><div class="label">Check your reasoning</div><p>${esc(f.question)}</p>
    <details><summary>Show worked answer</summary><p>${esc(f.answer)}</p></details></div>
    <section><div class="label">Research · 45 min</div>
    <h2>Read the evidence</h2>
    <a class="textlink" target="_blank" rel="noopener noreferrer" href="${paper.url}">${esc(paper.title)} ${ico('ext')}</a>
    <p>${esc(f.prompt)}</p>
    <a class="textlink" href="#paper/${paper.id}">Open reading journal</a></section>
    <section><div class="label">Practice · 120 min</div><h2>${l.id>26?'Project work':'Lab activity'}</h2>
    ${courseSource(lab,task)}
    <h3>Studio adaptation</h3><p>${esc(l.body)}</p>
    ${l.id===1?`<p>For a reproducible two-position check, use logits [[ln 3, 0], [0, 0]] and zero-based target IDs [0, 1]. Estimate the loss on paper before running the code. Add 1,000 to both logits in each row and check whether your implementation is stable.</p><details><summary>Reference calculation in PyTorch</summary><pre>import torch
from torch.nn.functional import cross_entropy

z = torch.tensor([[3., 1.], [1., 1.]]).double().log()
y = torch.tensor([0, 1])
loss = cross_entropy(z, y, reduction="none")
print(loss, loss.mean())  # 0.28768, 0.69315 → 0.49041
torch.testing.assert_close(
    loss, cross_entropy(z + 1000, y, reduction="none")
)</pre></details>`:''}</section>
    <section><div class="label">Assessment · 45 min</div><h2>Evidence to submit</h2><p>${esc(l.check)}</p>
    <p class="small muted">Include the prediction you made before the lab, the result, and one limitation. For a calculation, show units and assumptions. For an experiment, include the baseline and a reproducible command.</p></section>
    </div>`;
}

function seminarSidebar(l) {
  const f=FOUNDATIONS[l.id-1];
  const related=PAPERS.filter(p=>p.id===f.ref||p.week===l.week);
  return `<aside class="rightcol"><div class="panel"><h2>Session schedule</h2>
    ${[['Theory','90 min'],['Research','45 min'],['Practice','120 min'],['Assessment','45 min']].map(([title,time])=>`<div class="scale"><span>${title}</span><b>${time}</b></div>`).join('')}
    </div><div class="panel"><h2>Reading guides</h2>${related.map(p=>`<p class="lead"><a class="textlink" href="#paper/${p.id}">${esc(p.title)}</a></p>`).join('')}</div>
    <div class="panel"><h2>About this session</h2><p class="small">Open the university links for original lectures and assignments. Studio explanations, worked answers, and adapted exercises are written for this five-hour session. The final project applies academic project guidelines to a batching experiment.</p></div></aside>`;
}
