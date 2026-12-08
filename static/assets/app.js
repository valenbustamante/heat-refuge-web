/* Heat Refuge Project — single-page exhibit. No framework, no build step.
   Every number comes from data/site.json, exported by web/build.py from the
   project's saved artifacts. Visitor ratings never leave the browser. */
'use strict';

const CLS = ['Poor/Limited', 'Moderate', 'Good/Excellent'];
const RAW = ['Poor', 'Limited', 'Moderate', 'Good', 'Excellent'];
const MERGE = { Poor: 0, Limited: 0, Moderate: 1, Good: 2, Excellent: 2 };
const CVAR = ['var(--c-poor)', 'var(--c-mod)', 'var(--c-good)'];
const PATHWAYS = {
  visual: {
    name: 'Measurements', hard: 'Balanced random forest', soft: 'Soft visual Ridge',
    hint: 'Uses 12 measurements of the photo: how much tree, sky, street, shade and so on. They are saved for our photos; yours is measured first by a segmentation network, which takes a few seconds. Random forest approach by Mohammad Hassan.',
  },
  image: {
    name: 'Pixels', hard: 'Distilled ResNet50', soft: 'Soft visual Ridge',
    hint: 'Picks the class by looking at the photo itself through a pretrained ResNet50 network. The split of opinions comes from the same model as Measurements, so it is identical in both options.',
  },
};
const FEATURES = {
  frac_tree: 'Tree canopy', frac_vegetation: 'Other vegetation', frac_open_sky: 'Open sky',
  frac_street: 'Street', frac_sidewalk: 'Sidewalk', frac_building: 'Buildings',
  frac_vehicle: 'Vehicles', frac_urban_furniture: 'Street furniture',
  frac_shade_structure: 'Shade structures', frac_water: 'Water', sky_blue: 'Blue sky',
  ground_shadow: 'Ground shadow',
};
const PLAY_DEFAULT = ['Poor', 'Limited', 'Moderate', 'Moderate', 'Good'];

let D = null;
let API = { upload: false };
const byId = {};
const app = () => document.getElementById('app');
const $ = (sel) => document.querySelector(sel);

// ---------------------------------------------------------------- helpers
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v) => `${Math.round(v * 100)}%`;
const f3 = (v) => Number(v).toFixed(3);
const sum = (a) => a.reduce((x, y) => x + y, 0);
const argmax = (a) => a.indexOf(Math.max(...a));
const ci = (label) => CLS.indexOf(label);
const sw = (i) => `<i class="sw sw-${i}" aria-hidden="true"></i>`;
const cname = (label) => `${sw(ci(label))}${esc(label)}`;
const fmt = (n) => Number(n).toLocaleString('en-US');
const WORDS = ['none', 'one', 'two', 'three', 'four', 'five'];
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const countsOf = (votes) => { const c = [0, 0, 0]; votes.forEach((v) => { c[MERGE[v]] += 1; }); return c; };
const shares = (counts) => counts.map((c) => c / sum(counts));

/* The dataset's hybrid rule (modeling/finalize_model.py): the unique top class,
   or on a tie, the mean 1–3 score rounded with halves up. */
function hardRule(counts) {
  const top = Math.max(...counts);
  const winners = [0, 1, 2].filter((i) => counts[i] === top);
  const mean = (counts[0] + 2 * counts[1] + 3 * counts[2]) / sum(counts);
  if (winners.length === 1) return { idx: winners[0], tied: false, mean, top };
  return { idx: Math.floor(mean + 0.5) - 1, tied: true, mean, top };
}
const ruleNote = (counts) => {
  const r = hardRule(counts);
  return r.tied
    ? `A tie, so the average rating decides (${r.mean.toFixed(1)} on a 1–3 scale).`
    : `The most common class: ${WORDS[r.top]} of five ratings.`;
};

// ---------------------------------------------------------------- components
function bars(values, { thin = false, max = 1, labels = CLS, colors, fmtv = pct, subs } = {}) {
  const rows = labels.map((label, i) => {
    const w = Math.max(0, values[i] / max) * 100;
    return `<div class="k">${colors ? '' : sw(i)}${esc(label)}${subs ? `<small>${esc(subs[i])}</small>` : ''}</div>
      <div class="track"><div class="fill ${colors ? colors[i] : `c-${i}`}" style="width:${w.toFixed(2)}%"></div></div>
      <div class="v">${fmtv(values[i])}</div>`;
  }).join('');
  const aria = labels.map((l, i) => `${l} ${fmtv(values[i])}`).join(', ');
  return `<div class="bars${thin ? ' thin' : ''}" role="img" aria-label="${esc(aria)}">${rows}</div>`;
}

/* Several series per group on one shared scale. groups: [{label, swatch}], series: [{who, values, cls(i), est}] */
function compare(groups, series, { max = 1, fmtv = pct } = {}) {
  const body = groups.map((g, gi) => `
    <div class="cmp-k">${g.swatch !== undefined ? sw(g.swatch) : ''}${esc(g.label)}</div>
    ${series.map((s) => `<div class="cmp-row"><span class="who">${esc(s.who)}</span>
      <div class="track"><div class="fill ${s.cls(gi)}${s.est ? ' est' : ''}${s.values[gi] <= 0 ? ' zero' : ''}" style="width:${(Math.max(0, s.values[gi]) / max * 100).toFixed(2)}%"></div></div>
      <span class="v">${fmtv(s.values[gi])}</span></div>`).join('')}`).join('');
  const aria = series.map((s) => `${s.who}: ${groups.map((g, i) => `${g.label} ${fmtv(s.values[i])}`).join(', ')}`).join('; ');
  return `<div class="cmp" role="img" aria-label="${esc(aria)}">${body}</div>`;
}

function people(votes) {
  const chips = votes.map((v, i) => `<div class="person" role="listitem" style="border-top-color:${CVAR[MERGE[v]]}"><small>Person ${i + 1}</small><b>${esc(v)}</b></div>`).join('');
  return `<div class="people" role="list" aria-label="The five ratings">${chips}</div>`;
}

function photo(p, { eager = false } = {}) {
  const c = p.credit;
  return `<figure class="photo"><div class="frame"><img src="${esc(p.image)}" alt="${esc(p.title)}: street-level photo, ${esc(p.scene)} in ${esc(p.city)}" ${eager ? '' : 'loading="lazy"'} width="1600" height="${Math.round(1600 / p.ratio)}"></div>
    <figcaption class="credit">${esc(p.title)} · ${esc(c.attribution)} · ${esc(c.license)} · <a href="${esc(c.url)}" target="_blank" rel="noopener">source</a></figcaption></figure>`;
}

const block = (inner, id = '') => `<section class="block"${id ? ` id="${id}"` : ''}>${inner}</section>`;

// ================================================================= THE STUDY
const ST = { id: null, rating: null, submitted: false, play: [...PLAY_DEFAULT] };

function renderStudy() {
  if (!ST.id) ST.id = D.study_start;
  app().innerHTML = `
    ${block(`<div class="split" id="hero">${heroHTML()}</div>`)}
    <div id="targets">${targetsHTML()}</div>
    ${playHTML()}
    ${datasetHTML()}
    ${modelsHTML()}`;
  renderPlay();
}

function heroHTML() {
  const p = byId[ST.id];
  const right = ST.submitted ? revealHTML(p) : `
    <fieldset class="rate">
      <legend class="sr-only">Your rating</legend>
      <div class="rate-row">${RAW.map((r) => `<label><input type="radio" name="rating" value="${r}" ${ST.rating === r ? 'checked' : ''}><span>${r}</span></label>`).join('')}</div>
    </fieldset>
    <div class="row" style="margin-top:1.4rem">
      <button class="btn primary" data-action="submit" ${ST.rating ? '' : 'disabled'}>See what others said</button>
    </div>
    <p class="note">Your answer stays in your browser. It is not saved anywhere.</p>`;
  return `
    <div>
      ${photo(p, { eager: true })}
      <button class="link" data-action="next" style="margin-top:.9rem">Try another photo →</button>
    </div>
    <div>
      <div class="kicker">Rate this place</div>
      <h1>Based only on what you can see, how suitable is this place as a refuge from extreme heat?</h1>
      <p class="lead" style="font-size:1rem">Think about shade, trees, places to sit and shelter. Five people answered this same question for each of ${fmt(D.dataset.photos)} photos.</p>
      ${right}
    </div>`;
}

function revealHTML(p) {
  const same = p.votes.filter((v) => MERGE[v] === MERGE[ST.rating]).length;
  const allAgree = countsOf(p.votes).includes(5);
  return `
    <div style="margin-top:1.8rem">
      <div class="label">You said <strong>${esc(ST.rating)}</strong>. The five people said:</div>
      ${people(p.votes)}
      <p style="margin-top:1.1rem">${same === 0 ? 'None of them' : `${cap(WORDS[same])} of them`} gave an answer in the same group as yours (${CLS[MERGE[ST.rating]]}). ${allAgree ? 'Here, all five agreed with each other.' : 'Even people looking at the same photo disagree.'}</p>
      <a class="link" href="#targets" data-action="to-targets">How does this become training data? ↓</a>
    </div>`;
}

function targetsHTML() {
  if (!ST.submitted) return '';
  const p = byId[ST.id];
  const c = p.counts;
  const r = hardRule(c);
  const lost = 5 - c[r.idx];
  const unanimous = D.dataset.vote_patterns.find((x) => x.pattern === '5–0–0').count;
  return block(`
    <div class="block-head">
      <h2>Five opinions, two kinds of answer</h2>
      <p class="lead">The five ratings are grouped into three classes. A model can then learn either the single most likely class, or the whole split.</p>
    </div>
    <div class="pipeline">
      <div>
        <div class="step-title">Five ratings</div>
        <div class="stack-chips">${p.votes.map((v) => `<div style="border-left-color:${CVAR[MERGE[v]]}">${esc(v)}</div>`).join('')}</div>
      </div>
      <div class="arrow" aria-hidden="true">→</div>
      <div>
        <div class="step-title">Three classes</div>
        <div class="groups">${CLS.map((cl, i) => `<div><span>${cl}<br><span class="small muted">${['Poor + Limited', 'Moderate', 'Good + Excellent'][i]}</span></span><span class="dots" aria-label="${c[i]} ratings">${Array.from({ length: c[i] }, () => `<i class="bg-${i}"></i>`).join('') || '<span class="small muted">0</span>'}</span></div>`).join('')}</div>
      </div>
      <div class="arrow" aria-hidden="true">→</div>
      <div class="outcomes">
        <div class="outcome">
          <div class="label">Hard label: one answer</div>
          <div class="verdict">${sw(r.idx)}<span>${CLS[r.idx]}</span></div>
          <p class="note">${esc(ruleNote(c))}</p>
        </div>
        <div class="outcome">
          <div class="label">Soft label: the full split</div>
          ${bars(shares(c), { thin: true })}
        </div>
      </div>
    </div>
    <p class="lead" style="margin-top:2.4rem;color:var(--ink-2)">${lost === 0
    ? `Here both answers say the same thing. That is uncommon: only ${pct(unanimous / D.dataset.photos)} of the photos were this clear-cut.`
    : `The single answer hides ${WORDS[lost]} of the five opinions. The split keeps them, which is why the project trains a second model for it.`}</p>`);
}

// ---------------------------------------------------------------- playground
function playHTML() {
  return block(`
    <div class="block-head">
      <h2>Try it: change the five ratings</h2>
      <p class="lead">Make the raters agree, disagree, or split evenly, and watch how each answer reacts.</p>
    </div>
    <div class="playbox">
      <div class="flag">Made-up ratings for practice. This does not change the real data.</div>
      <div class="voters">${ST.play.map((v, k) => `
        <label>Person ${k + 1}
          <select data-play="${k}" style="--c:${CVAR[MERGE[v]]}">${RAW.map((r) => `<option ${r === v ? 'selected' : ''}>${r}</option>`).join('')}</select>
        </label>`).join('')}
      </div>
      <div id="play-out" aria-live="polite"></div>
      <button class="link" data-action="reset" style="margin-top:1.4rem">Reset</button>
    </div>`);
}

function renderPlay() {
  const out = document.getElementById('play-out');
  if (!out) return;
  const c = countsOf(ST.play);
  const r = hardRule(c);
  let text;
  if (c[r.idx] === 5) text = 'Everyone agrees, so both answers say the same thing.';
  else if (r.tied && c[r.idx] < r.top) text = `It’s a tie, so the average decides and picks ${CLS[r.idx]}, which only ${WORDS[c[r.idx]]} person chose. The split shows what really happened.`;
  else if (r.tied) text = `It’s a tie, and the average tips it toward ${CLS[r.idx]}. The split keeps the tie visible.`;
  else text = `${CLS[r.idx]} wins with ${WORDS[c[r.idx]]} votes. The single answer forgets the other ${WORDS[5 - c[r.idx]]}; the split remembers them.`;
  out.innerHTML = `
    <div class="answer-pair">
      <div><div class="label">One answer</div><div class="verdict">${sw(r.idx)}<span>${CLS[r.idx]}</span></div></div>
      <div><div class="label">The full split</div>${bars(shares(c), { thin: true })}</div>
    </div>
    <p style="margin-top:1.4rem">${esc(text)}</p>`;
}

// ---------------------------------------------------------------- dataset
function datasetHTML() {
  const ds = D.dataset;
  const order = ['Lakeside park', 'Street in Seville', 'Plaza with people', 'Street in Bangkok', 'Historic archway', 'Park in Mexico City', 'Street in Tokyo', 'Plaza in Rome', 'Street in Paris'];
  const picks = order.map((t) => D.photos.find((p) => p.title === t)).filter(Boolean);
  const tiles = picks.map((p, i) => `<figure class="${i === 0 ? 'big' : ''}" title="${esc(p.credit.attribution)} · ${esc(p.credit.license)}">
      <img src="${esc(i === 0 ? p.image : p.thumb)}" alt="${esc(p.title)}" loading="lazy"><figcaption>${esc(p.city)}</figcaption></figure>`).join('');
  return block(`
    <div class="block-head">
      <h2>The photographs</h2>
      <p class="lead">Street-level photos of streets, plazas and parks from open image collections. Each keeps its original licence; credits are at the bottom of the page.</p>
    </div>
    <div class="stats">
      <div class="stat"><b>${fmt(ds.photos)}</b><span>photographs</span></div>
      <div class="stat"><b>${fmt(ds.ratings)}</b><span>ratings, five per photo</span></div>
      <div class="stat"><b>${ds.cities}</b><span>cities</span></div>
    </div>
    <div class="mosaic">${tiles}</div>
    <p class="note" style="margin-top:1.2rem">A hand-picked sample, not a survey. Places rated Good/Excellent are rare: ${ds.class_counts['Good/Excellent']} of ${fmt(ds.photos)} photos.</p>`);
}

// ---------------------------------------------------------------- models
function modelsHTML() {
  const p = byId[D.study_start];
  const pred = p.pred.visual;
  return block(`
    <div class="block-head">
      <h2>Two models, two questions</h2>
      <p class="lead">The project trains a separate model for each kind of answer.</p>
    </div>
    <div class="questions">
      <div>
        <div class="label">Hard-label model</div>
        <h3>“Which single class fits this place best?”</h3>
        <div class="verdict" style="font-size:1.4rem">${sw(ci(pred.label))}<span>${esc(pred.label)}</span></div>
        <p class="note">Its answer for the porch photo above: one class.</p>
      </div>
      <div>
        <div class="label">Soft-label model</div>
        <h3>“How would five people split their ratings?”</h3>
        ${bars(pred.soft, { thin: true })}
        <p class="note">Its answer for the same photo: a share for each class. This is not the first model’s confidence.</p>
      </div>
    </div>
    <div class="row" style="margin-top:2.6rem">
      <a class="btn primary" href="#/experiment">Try the models →</a>
      <span class="muted small">On our photos or your own.</span>
    </div>`);
}

// ================================================================= EXPERIMENT
const EX = { mode: 'dataset', id: null, pathway: 'visual', upload: null, uploadSeq: 0, result: null, resultKey: null, running: false, error: null, compare: false, token: 0 };
const exKey = () => (EX.mode === 'dataset' ? `d:${EX.id}:${EX.pathway}` : `u:${EX.uploadSeq}:${EX.pathway}`);

function invalidate() {
  EX.token += 1;
  EX.running = false; EX.error = null; EX.compare = false;
  if (EX.result && EX.resultKey !== exKey()) EX.result = null;
}

function renderExperiment() {
  if (!EX.id) EX.id = D.photos[0].id;
  app().innerHTML = `
    <div class="intro">
      <h1>Try the models</h1>
      <p class="lead">Pick a photo, run both models, and compare their answers with what people said.</p>
    </div>
    <div class="lab">
      <div>
        <div class="seg" role="group" aria-label="Photo source">
          <button data-mode="dataset" aria-pressed="${EX.mode === 'dataset'}">Our photos</button>
          <button data-mode="upload" aria-pressed="${EX.mode === 'upload'}">Your photo</button>
        </div>
        <div id="ex-input" style="margin-top:1.2rem"></div>
      </div>
      <div class="panel">
        <div class="control" id="ex-controls"></div>
        <div class="out" id="ex-out" aria-live="polite"></div>
      </div>
    </div>
    <section class="block" id="schemas"></section>`;
  renderInput(); renderControls(); renderOut(); renderSchemas();
}

function renderInput() {
  const el = document.getElementById('ex-input');
  if (EX.mode === 'dataset') {
    el.innerHTML = `${photo(byId[EX.id], { eager: true })}
      <div class="strip" role="group" aria-label="Choose a photo">${D.photos.map((x) => `<button data-photo="${esc(x.id)}" aria-pressed="${x.id === EX.id}" title="${esc(x.title)}"><img src="${esc(x.thumb)}" alt="${esc(x.title)}" loading="lazy"></button>`).join('')}</div>
      <p class="note" style="margin-top:.4rem">Photos from the training set. Test-set scores are on the Results page.</p>`;
    return;
  }
  if (!API.upload) {
    el.innerHTML = '<div class="drop"><p><strong>Uploads aren’t available on this version of the site.</strong></p><p class="small muted">They need the Python model server (see the project README). You can still try every photo under “Our photos”.</p></div>';
    return;
  }
  el.innerHTML = EX.upload
    ? `<figure class="photo"><div class="frame"><img src="${EX.upload.url}" alt="Your photo"></div><figcaption class="credit">${esc(EX.upload.name)}</figcaption></figure>
       <label class="link" for="file-input" style="display:inline-block;margin-top:.9rem;cursor:pointer">Choose a different photo</label>
       <input id="file-input" class="sr-only" type="file" accept="image/jpeg,image/png,image/webp">`
    : `<div class="drop" id="drop"><p><strong>Drop a street photo here</strong></p><p class="small muted">or choose a JPG, PNG or WebP file (up to 15 MB)</p>
       <label class="sr-only" for="file-input">Photo to analyse</label><input id="file-input" type="file" accept="image/jpeg,image/png,image/webp"></div>`;
  el.insertAdjacentHTML('beforeend', '<p class="note">Your photo is only used to run the models. It is not stored.</p>');
}

function renderControls() {
  const ready = EX.mode === 'dataset' || (API.upload && EX.upload);
  document.getElementById('ex-controls').innerHTML = `
    <div class="label">How should the models look at the photo?</div>
    <div class="seg" role="group" aria-label="Model input">
      ${['visual', 'image'].map((k) => `<button data-pathway="${k}" aria-pressed="${EX.pathway === k}">${PATHWAYS[k].name}</button>`).join('')}
    </div>
    <p class="hint">${esc(PATHWAYS[EX.pathway].hint)}</p>
    <button class="btn primary wide" data-action="run" style="margin-top:1.2rem" ${ready && !EX.running ? '' : 'disabled'}>Run the models</button>`;
}

function renderOut() {
  const el = document.getElementById('ex-out');
  if (EX.running) { el.innerHTML = '<p class="working">Analysing your photo… the first run can take up to a minute.</p>'; return; }
  if (EX.error) { el.innerHTML = `<div class="notice">${esc(EX.error)}</div>`; return; }
  if (!EX.result || EX.resultKey !== exKey()) {
    el.innerHTML = `<p class="muted-box">${EX.resultKey ? 'You changed the photo or the input. Run the models again.' : 'The two answers will appear here.'}</p>`;
    return;
  }
  const pw = PATHWAYS[EX.pathway];
  const res = EX.result;
  const h = ci(res.label);
  const sentence = argmax(res.soft) === h
    ? `Both models lean toward ${CLS[h]}.`
    : 'The two models lean different ways. That isn’t necessarily a mistake: they answer different questions.';
  let human;
  if (EX.mode === 'dataset') {
    const p = byId[EX.id];
    human = `<div class="part">
      <button class="btn wide" data-action="compare" aria-expanded="${EX.compare}">${EX.compare ? 'Hide what people said' : 'Compare with what people said'}</button>
      ${EX.compare ? `<div style="margin-top:1.4rem">
        ${people(p.votes)}
        <p style="margin:1.1rem 0">People’s answer: <strong>${cname(p.label)}</strong>. The model ${res.label === p.label ? 'gave the <strong>same</strong> answer.' : `said <strong>${esc(res.label)}</strong> instead.`}</p>
        ${compare(CLS.map((c, i) => ({ label: c, swatch: i })), [
    { who: 'People', values: shares(p.counts), cls: (i) => `c-${i}` },
    { who: 'Model', values: res.soft, cls: (i) => `c-${i}`, est: true }])}
        <div class="legend"><span><i class="solid"></i>What people said</span><span><i class="outline"></i>Model’s estimate</span></div>
      </div>` : ''}</div>`;
  } else {
    human = '';
  }
  const tech = EX.pathway === 'visual'
    ? `<table class="data"><thead><tr><th>Class</th><th class="r">Forest score</th><th class="r">Soft share</th></tr></thead><tbody>${CLS.map((c, i) => `<tr><td>${cname(c)}</td><td class="r num">${f3(res.scores[i])}</td><td class="r num">${f3(res.soft[i])}</td></tr>`).join('')}</tbody></table>
       <table class="data" style="margin-top:1.2rem"><thead><tr><th>${EX.mode === 'dataset' ? 'Saved measurement' : 'Measured from your photo'}</th><th class="r">Value</th></tr></thead><tbody>${Object.entries(res.features).map(([k, v]) => `<tr><td>${esc(FEATURES[k] || k)}</td><td class="r num">${v === null ? 'missing' : f3(v)}</td></tr>`).join('')}</tbody></table>`
    : `<table class="data"><thead><tr><th>Class</th><th class="r">Raw score</th><th class="r">Soft share</th></tr></thead><tbody>${CLS.map((c, i) => `<tr><td>${cname(c)}</td><td class="r num">${f3(res.raw_scores[i])}</td><td class="r num">${f3(res.soft[i])}</td></tr>`).join('')}</tbody></table>
       <p class="note">Raw scores are not probabilities; the highest one wins.</p>`;
  el.innerHTML = `
    <div class="part">
      <div class="label">Single answer</div>
      <div class="verdict">${sw(h)}<span>${esc(res.label)}</span></div>
    </div>
    <div class="part">
      <div class="label">Expected split of opinions</div>
      ${bars(res.soft)}
      <p style="margin-top:1rem">${esc(sentence)}</p>
    </div>
    ${human}
    <div class="part">
      <p class="small" style="margin-bottom:.8rem"><a href="#schemas" data-action="to-schemas">See the models behind this option ↓</a></p>
      <details class="more"><summary>Technical details</summary><div class="scroll-x">${tech}</div></details>
    </div>`;
}

const SCHEMAS = {
  visual: {
    input: ['Our photos or yours', 'Ours were measured once, before any modelling; yours is measured when you run the models.'],
    rep: ['12 visual measurements', 'A segmentation network (UperNet-ConvNeXt, trained on ADE20K) labels every pixel. The measurements are the share of the image covered by trees, other vegetation, open sky, street, sidewalk, buildings, vehicles, street furniture, shade structures and water, plus blue-sky and ground-shadow scores.'],
    hard: ['Balanced random forest', 'Missing values filled with the median. 300 decision trees, with rare classes weighted up, vote on one class.'],
    credit: 'Approach by our classmate Mohammad Hassan, from his Phase 2b competition entry.',
    soft: ['Soft visual Ridge', 'Median fill and standardisation, then a linear ridge regression (α = 30) that outputs three shares.'],
    training: 'Both models were fitted on the same 360 photos (train + validation). The forest learned one class per photo; the Ridge learned the vote shares (75% vote shares + 25% hard label).',
  },
  image: {
    input: ['Any photo', 'Padded to 320 × 320 so nothing is cropped.'],
    rep: ['Frozen ResNet50 features', 'An image network pretrained on ImageNet and not retrained here. Its features are pooled in top, middle and bottom bands, plus simple colour and brightness summaries.'],
    hard: ['Distilled ResNet50 head', 'A cosine-kernel ridge on the layout, texture and colour features. It learned from hard labels, vote shares and the forest’s answers (35 / 32.5 / 32.5%); the forest is only used during training.'],
    soft: ['Soft visual Ridge', 'The same split model as Measurements, applied to the photo’s 12 measurements, so both options always show the same split.'],
    training: 'Both models were fitted on the same 360 photos (train + validation). Only the single class differs between the two options.',
  },
};

function schemaHTML(key) {
  const s = SCHEMAS[key];
  const node = (label, [title, text], extra = '') => `<div class="node"><div class="label">${label}</div><b>${esc(title)}</b><span>${esc(text)}</span>${extra}</div>`;
  return `<figure class="schema${EX.pathway === key ? ' active' : ''}" aria-label="Model schema: ${esc(PATHWAYS[key].name)}">
    <figcaption><span class="schema-name">${esc(PATHWAYS[key].name)}</span>${EX.pathway === key ? '<span class="schema-sel">selected</span>' : ''}</figcaption>
    <div class="schema-grid">
      ${node('Input', s.input)}
      <div class="arr" aria-hidden="true">→</div>
      ${node('Representation', s.rep)}
      <div class="arr fork" aria-hidden="true"><span>→</span><span>→</span></div>
      <div class="pair">
        ${node('Hard-label model', s.hard, s.credit ? `<em class="credit-line">${esc(s.credit)}</em>` : '')}
        ${node('Soft-label model', s.soft)}
      </div>
      <div class="arr fork" aria-hidden="true"><span>→</span><span>→</span></div>
      <div class="pair">
        <div class="node out-node"><div class="label">Output</div><b>One class</b><span>Poor/Limited, Moderate or Good/Excellent.</span></div>
        <div class="node out-node"><div class="label">Output</div><b>Three shares</b><span>An estimate of how five people would split, summing to 100%.</span></div>
      </div>
    </div>
    <p class="note">${esc(s.training)}</p>
  </figure>`;
}

function renderSchemas() {
  const el = document.getElementById('schemas');
  if (!el) return;
  el.innerHTML = `<div class="block-head">
      <h2>The models behind each option</h2>
      <p class="lead">Each option has its own model for the single class. The split of opinions always comes from the same model, Soft visual Ridge, so it does not change with the option.</p>
    </div>
    ${schemaHTML('visual')}${schemaHTML('image')}`;
}

async function run() {
  const key = exKey();
  if (EX.mode === 'dataset') {
    // One split model for both options: always the saved Soft visual Ridge split.
    EX.result = { ...byId[EX.id].pred[EX.pathway], soft: byId[EX.id].pred.visual.soft };
    EX.resultKey = key; EX.compare = false;
    renderOut();
    return;
  }
  if (!EX.upload || !API.upload) return;
  const token = ++EX.token;
  EX.running = true; EX.error = null;
  renderOut(); renderControls();
  try {
    const body = new FormData();
    body.append('file', EX.upload.file);
    const visual = EX.pathway === 'visual';
    const r = await fetch(visual ? 'api/predict/measure' : 'api/predict', { method: 'POST', body });
    const data = await r.json().catch(() => ({}));
    if (token !== EX.token) return;
    if (!r.ok) throw new Error(data.detail || `The model server returned ${r.status}.`);
    const soft = CLS.map((c) => data.soft_distribution[c]);
    EX.result = visual
      ? { label: data.label, scores: CLS.map((c) => data.class_scores[c]), soft, features: data.measurements }
      : { label: data.label, raw_scores: CLS.map((c) => data.raw_scores[c]), soft };
    EX.resultKey = key;
  } catch (err) {
    if (token !== EX.token) return;
    EX.error = err.message || 'Something went wrong.';
  }
  EX.running = false;
  renderOut(); renderControls();
}

function setUpload(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) { EX.error = 'Please choose a JPG, PNG or WebP photo.'; renderOut(); return; }
  if (EX.upload) URL.revokeObjectURL(EX.upload.url);
  EX.uploadSeq += 1;
  EX.upload = { file, url: URL.createObjectURL(file), name: file.name };
  invalidate();
  renderInput(); renderControls(); renderOut();
}

// ================================================================= RESULTS
function renderResults() {
  const ds = D.dataset;
  const a = D.agreement;
  const hard = D.hard;
  const soft = D.soft;
  const n = ds.photos;
  const testCls = ds.class_by_split.test;
  const pat = ds.vote_patterns;
  const unanimous = pat.find((p) => p.pattern === '5–0–0').count;
  const patNames = { '5–0–0': 'All five agree', '4–1–0': 'Four against one', '3–2–0': 'Three against two', '3–1–1': 'Three, one, one', '2–2–1': 'A tie' };
  const m = Object.fromEntries(hard.models.map((x) => [x.key, x]));
  const gain = 1 - soft.models[1].js / soft.models[0].js;

  const cm = (key, title) => {
    const M = hard.confusion[key];
    const rows = M.map((row, i) => `<tr><th class="rowh" scope="row">${CLS[i]}</th>${row.map((v, j) => {
      const s = v / Math.max(1, sum(row));
      return `<td style="background:rgba(201,78,32,${(s * 0.85).toFixed(3)});color:${s > 0.55 ? '#fff' : 'var(--ink)'}${i === j ? ';outline:1.5px solid var(--ink);outline-offset:-3px' : ''}">${v}</td>`;
    }).join('')}</tr>`).join('');
    return `<div class="cm"><h3>${title}</h3><div class="scroll-x"><table><thead><tr><th class="rowh">people ↓ · model →</th>${CLS.map((c) => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div></div>`;
  };

  const f1 = `
    <div class="finding">
      <div>
        <div class="kicker">People</div>
        <div class="big-stat">${pct(unanimous / n)}</div>
        <h2>of photos got the same answer from all five people</h2>
        <p class="lead">Even after grouping the ratings into three classes, people usually disagree. In ${pct(pat.find((p) => p.tie).count / n)} of photos the vote was tied.</p>
      </div>
      <div>
        <div class="label">How the five ratings split, all ${fmt(n)} photos</div>
        ${bars(pat.map((p) => p.count), { labels: pat.map((p) => patNames[p.pattern]), subs: pat.map((p) => p.pattern), max: Math.max(...pat.map((p) => p.count)), colors: pat.map((p) => (p.tie ? 'c-accent' : 'c-dark')), fmtv: fmt })}
        <div class="details-wrap"><details class="more"><summary>Agreement statistics</summary>
          <div class="scroll-x"><table class="data"><thead><tr><th>Measure (higher = more agreement)</th><th class="r">5 categories</th><th class="r">3 classes</th></tr></thead><tbody>
            <tr><td>Pairs of people giving the same answer</td><td class="r num">${pct(a.five.exact)}</td><td class="r num">${pct(a.three.exact)}</td></tr>
            <tr><td>Fleiss’ kappa (0 = chance level)</td><td class="r num">${f3(a.five.kappa)}</td><td class="r num">${f3(a.three.kappa)}</td></tr>
            <tr><td>Krippendorff’s alpha, ordinal</td><td class="r num">${f3(a.five.alpha)}</td><td class="r num">${f3(a.three.alpha)}</td></tr>
          </tbody></table></div>
          <p class="note">Agreement beyond chance is low on both scales, so disagreement is part of the task rather than noise to remove.</p>
        </details></div>
      </div>
    </div>`;

  const f2 = `
    <div class="finding">
      <div>
        <div class="kicker">Picking one class</div>
        <div class="big-stat">${pct(m.forest.accuracy)}</div>
        <h2>accuracy, but always guessing “Poor/Limited” already gets ${pct(m.majority.accuracy)}</h2>
        <p class="lead">Most test photos are Poor/Limited, so the project’s main metric is macro-F1, which gives every class equal weight. Both models clearly beat the baseline on it.</p>
      </div>
      <div>
        <div class="label">Test set, ${hard.test_n} photos · higher is better</div>
        ${compare(hard.models.map((x) => ({ label: x.key === 'majority' ? 'Always “Poor/Limited”' : x.name })), [
    { who: 'Accuracy', values: hard.models.map((x) => x.accuracy), cls: (i) => (i === 0 ? 'c-base' : 'c-dark') },
    { who: 'Macro-F1', values: hard.models.map((x) => x.macro_f1), cls: (i) => (i === 0 ? 'c-base' : 'c-accent') }], { fmtv: f3 })}
        <p class="note">Balanced random forest approach by our classmate Mohammad Hassan.</p>
        <div class="details-wrap">
          <details class="more"><summary>Where the mistakes are</summary>
            <div class="cm-pair">${cm('forest', 'Balanced random forest')}${cm('distilled', 'Distilled ResNet50')}</div>
            <p class="note">Of the ${testCls['Good/Excellent']} Good/Excellent test photos, the forest found ${hard.confusion.forest[2][2]} and the image model ${hard.confusion.distilled[2][2]}.</p>
          </details>
        </div>
      </div>
    </div>`;

  const f3block = `
    <div class="finding">
      <div>
        <div class="kicker">Predicting disagreement</div>
        <div class="big-stat">${pct(gain)}</div>
        <h2>closer to people’s real split than a fixed guess</h2>
        <p class="lead">The soft models are compared with a baseline that gives every photo the same average split. Both beat it: they pick up part of what divides people. The app uses the closer one, the measurements model, for every split it shows.</p>
      </div>
      <div>
        <div class="label">Distance from people’s real split · lower is better</div>
        ${bars(soft.models.map((x) => x.js), { labels: ['Same guess for every photo', 'Soft model · measurements', 'Soft model · pixels'], max: 0.2, colors: ['c-base', 'c-accent', 'c-accent'], fmtv: f3 })}
        <div class="details-wrap"><details class="more"><summary>About this measure, and other metrics</summary>
          <p class="small">The distance is the Jensen–Shannon divergence: 0 when two splits are identical, 1 when they have nothing in common. The big number above compares the measurements model with the fixed guess.</p>
          <div class="scroll-x"><table class="data"><thead><tr><th>Model</th><th class="r">JS ↓</th><th class="r">Cross-entropy ↓</th><th class="r">Disagreement error ↓</th><th class="r">Disagreement ranking ↑</th></tr></thead><tbody>
            ${soft.models.map((x) => `<tr><td>${esc(x.name)}</td><td class="r num">${f3(x.js)}</td><td class="r num">${f3(x.cross_entropy)}</td><td class="r num">${f3(x.entropy_mae)}</td><td class="r num">${x.entropy_spearman === null ? '—' : f3(x.entropy_spearman)}</td></tr>`).join('')}
          </tbody></table></div>
          <p class="note">Test set, ${hard.test_n} photos. The ranking column asks whether a model can tell contested photos from clear-cut ones (Spearman correlation).</p>
        </details></div>
      </div>
    </div>`;

  const examples = D.heldout && D.heldout.length ? block(`
    <div class="block-head"><h2>A few test photos</h2><p class="lead">Photos the models never learned from.</p></div>
    <div class="examples">${D.heldout.map((p) => `<div class="example">${photo(p)}
        <h3>${{ agree: 'Everyone agrees', split: 'A tied vote', rare: 'A rare “good” place', wrong: 'A hard case' }[p.kind] || ''}</h3>
        <p class="small">People: <strong>${esc(p.label)}</strong> · forest: ${esc(p.pred.visual.label)} · image model: ${esc(p.pred.image.label)}</p>
        ${compare(CLS.map((c, i) => ({ label: c, swatch: i })), [
    { who: 'People', values: shares(p.counts), cls: (i) => `c-${i}` },
    { who: 'Model', values: p.pred.visual.soft, cls: (i) => `c-${i}`, est: true }])}
      </div>`).join('')}</div>
    <div class="legend"><span><i class="solid"></i>What people said</span><span><i class="outline"></i>Soft model (measurements)</span></div>`) : '';

  app().innerHTML = `
    <div class="intro">
      <h1>What we found</h1>
      <p class="lead">Three findings from ${fmt(n)} rated photos and the models trained on them.</p>
    </div>
    ${block(f1)}${block(f2)}${block(f3block)}${examples}
    ${block(`
      <div class="block-head"><h2>Keep in mind</h2></div>
      <div class="limits">
        <div><h3>It’s about looks, not heat</h3><p>The models predict how suitable a place <em>looks</em>. They measure nothing about temperature or safety.</p></div>
        <div><h3>A small, hand-picked sample</h3><p>${fmt(n)} photos from ${ds.cities} cities, with only ${ds.class_counts['Good/Excellent']} rated Good/Excellent.</p></div>
        <div><h3>Opinions are subjective</h3><p>Five people per photo show that people disagree, but they can’t stand in for what everyone would think.</p></div>
        <div><h3>Uploads can’t be checked</h3><p>Your own photos have no human ratings, and very different photos (indoors, at night) are outside what the models learned.</p></div>
      </div>`)}`;
}

// ================================================================= shell
function renderFooter() {
  const all = [...D.photos, ...(D.heldout || [])];
  document.getElementById('footer').innerHTML = `<div class="foot">
      <div>
        <p><strong>Heat Refuge Project</strong> · ARI 410/510 Machine Learning<br>By Suleman Saddet, David Vargas and Valentina Bustamante.</p>
        <p class="small">Balanced random forest approach by Mohammad Hassan. Perceived visual suitability, not measured temperature.</p>
      </div>
      <details class="more"><summary>Photo credits (${all.length})</summary>
        <ul class="credits-list">${all.map((p) => `<li>${esc(p.title)} — ${esc(p.credit.attribution)} · ${esc(p.credit.license)} · <a href="${esc(p.credit.url)}" target="_blank" rel="noopener">source</a></li>`).join('')}</ul>
      </details></div>`;
}

const ROUTES = { study: renderStudy, experiment: renderExperiment, results: renderResults };
const TITLES = { study: 'The Study', experiment: 'Experiment', results: 'Results' };

function route() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const page = ROUTES[name] ? name : 'study';
  document.querySelectorAll('.nav a').forEach((a) => {
    if (a.dataset.route === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  document.title = `${TITLES[page]} · Heat Refuge Project`;
  ROUTES[page]();
  window.scrollTo(0, 0);
}

// ---------------------------------------------------------------- events
document.addEventListener('click', (e) => {
  const t = e.target.closest('[data-action],[data-photo],[data-mode],[data-pathway]');
  if (!t || t.disabled) return;
  if (t.dataset.photo) {
    if (EX.id === t.dataset.photo) return;
    EX.id = t.dataset.photo;
    invalidate();
    const scroll = t.parentElement.scrollLeft;
    renderInput();
    const strip = $('.strip');
    strip.scrollLeft = scroll;
    strip.querySelector(`[data-photo="${CSS.escape(EX.id)}"]`)?.focus({ preventScroll: true });
    renderOut();
    return;
  }
  if (t.dataset.mode) {
    if (EX.mode === t.dataset.mode) return;
    EX.mode = t.dataset.mode;
    invalidate();
    document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === EX.mode)));
    renderInput(); renderControls(); renderOut(); renderSchemas();
    return;
  }
  if (t.dataset.pathway) {
    if (EX.pathway === t.dataset.pathway) return;
    EX.pathway = t.dataset.pathway;
    invalidate();
    renderControls(); renderOut(); renderSchemas();
    $(`[data-pathway="${EX.pathway}"]`)?.focus();
    return;
  }
  switch (t.dataset.action) {
    case 'submit':
      if (!ST.rating) return;
      ST.submitted = true;
      document.getElementById('hero').innerHTML = heroHTML();
      document.getElementById('targets').innerHTML = targetsHTML();
      break;
    case 'next': {
      const i = D.photos.findIndex((p) => p.id === ST.id);
      ST.id = D.photos[(i + 1) % D.photos.length].id;
      ST.rating = null; ST.submitted = false;
      document.getElementById('hero').innerHTML = heroHTML();
      document.getElementById('targets').innerHTML = '';
      $('[data-action="next"]').focus({ preventScroll: true });
      break;
    }
    case 'to-schemas':
      e.preventDefault();
      document.getElementById('schemas').scrollIntoView({ behavior: 'smooth' });
      break;
    case 'to-targets':
      e.preventDefault();
      document.getElementById('targets').scrollIntoView({ behavior: 'smooth' });
      break;
    case 'reset':
      ST.play = [...PLAY_DEFAULT];
      document.querySelectorAll('[data-play]').forEach((s) => { s.value = ST.play[+s.dataset.play]; s.style.setProperty('--c', CVAR[MERGE[s.value]]); });
      renderPlay();
      break;
    case 'run': run(); break;
    case 'compare':
      EX.compare = !EX.compare;
      renderOut();
      $('[data-action="compare"]')?.focus({ preventScroll: true });
      break;
    default:
  }
});

document.addEventListener('change', (e) => {
  const t = e.target;
  if (t.name === 'rating') {
    ST.rating = t.value;
    const b = $('[data-action="submit"]');
    if (b) b.disabled = false;
  } else if (t.dataset.play !== undefined) {
    ST.play[+t.dataset.play] = t.value;
    t.style.setProperty('--c', CVAR[MERGE[t.value]]);
    renderPlay();
  } else if (t.id === 'file-input') {
    setUpload(t.files[0]);
  }
});

['dragover', 'dragleave', 'drop'].forEach((type) => document.addEventListener(type, (e) => {
  const drop = e.target.closest?.('#drop');
  if (!drop) return;
  e.preventDefault();
  drop.classList.toggle('over', type === 'dragover');
  if (type === 'drop') setUpload(e.dataTransfer.files[0]);
}));

async function checkApi() {
  try {
    const r = await fetch('api/health', { cache: 'no-store' });
    if (!r.ok) throw new Error();
    API = { upload: !!(await r.json()).upload };
  } catch {
    API = { upload: false };
  }
  if (document.getElementById('ex-input') && EX.mode === 'upload') { renderInput(); renderControls(); }
}

async function boot() {
  try {
    const r = await fetch('data/site.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    D = await r.json();
  } catch (err) {
    app().innerHTML = `<div style="padding:3rem 0"><h1>The data could not be loaded</h1><p class="lead">Run <code>python web/build.py</code>, then serve the <code>web/static</code> folder over HTTP. (${esc(err.message)})</p></div>`;
    return;
  }
  [...D.photos, ...(D.heldout || [])].forEach((p) => { byId[p.id] = p; });
  renderFooter();
  window.addEventListener('hashchange', () => { if (!location.hash || location.hash.startsWith('#/')) route(); });
  route();
  checkApi();
}

boot();
