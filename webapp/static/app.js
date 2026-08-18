/* BioAnnot launcher UI.
 *
 * The form is generated from /api/schema, so a new setting in src/config.py
 * shows up here as soon as it has schema metadata — nothing to edit in this file.
 */

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) node.append(kid);
  return node;
};

let SCHEMA = null;         // {groups, fields, defaults, api_key}
let STREAM = null;         // active EventSource
let CURRENT_RUN = null;    // run_id of the run being displayed
const WEIGHT_FIELDS = [];  // scoring-weight inputs, for the live sum check

/* ------------------------------------------------------------------ tabs */

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.remove('is-active'));
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('is-active'));
    tab.classList.add('is-active');
    $('#panel-' + tab.dataset.tab).classList.add('is-active');
    if (tab.dataset.tab === 'history') loadHistory();
  });
});

/* ------------------------------------------------------------ form build */

async function loadSchema() {
  SCHEMA = await (await fetch('/api/schema')).json();

  if (!SCHEMA.api_key.set) $('#key-warning').hidden = false;

  // The two primary inputs live in the HTML; fill them from the current config.
  $('#disease_context').value = SCHEMA.defaults.disease_context || '';
  const dcField = SCHEMA.fields.find((f) => f.name === 'disease_context');
  fillDatalist($('#dl-disease_context'), dcField.suggestions);

  const container = $('#advanced-groups');
  for (const group of SCHEMA.groups) {
    if (group === 'Run') continue;               // rendered above, not in Advanced
    const fields = SCHEMA.fields.filter((f) => f.group === group);
    if (!fields.length) continue;

    const grid = el('div', { class: 'group-grid' });
    fields.forEach((f) => grid.append(buildField(f)));
    container.append(el('div', { class: 'group' }, el('h3', { text: group }), grid));
  }
  updateWeightSum();
  updateGeneCount();
}

function fillDatalist(list, values) {
  if (!list || !values) return;
  values.forEach((v) => list.append(el('option', { value: v })));
}

function buildField(f) {
  const id = 'cfg-' + f.name;
  const value = SCHEMA.defaults[f.name] ?? '';
  const wrap = el('div', { class: 'field' + (f.widget === 'textarea' ? ' span-2' : '') });

  if (f.widget === 'checkbox') {
    const input = el('input', { type: 'checkbox', id, 'data-name': f.name });
    input.checked = value === 'true';
    input.disabled = f.app_managed;
    wrap.className = 'field';
    wrap.append(
      el('div', { class: 'field-check' }, input, el('label', { for: id, text: f.label })),
      el('p', { class: 'help', text: f.help })
    );
    return wrap;
  }

  let input;
  if (f.widget === 'textarea') {
    input = el('textarea', { id, rows: 2, 'data-name': f.name });
    input.value = value;
  } else if (f.widget === 'select') {
    input = el('select', { id, 'data-name': f.name });
    f.choices.forEach((c) => input.append(el('option', { value: c, text: c })));
    input.value = value;
  } else {
    const isNum = f.widget === 'number';
    input = el('input', {
      type: isNum ? 'number' : 'text',
      id,
      'data-name': f.name,
      min: f.minimum,
      max: f.maximum,
      step: f.step,
      list: f.suggestions.length ? 'dl-' + f.name : null,
      autocomplete: 'off',
    });
    input.value = value;
    if (f.suggestions.length) {
      const list = el('datalist', { id: 'dl-' + f.name });
      fillDatalist(list, f.suggestions);
      wrap.append(list);
    }
  }
  input.disabled = f.app_managed;

  if (f.name.startsWith('weight_')) {
    WEIGHT_FIELDS.push(input);
    input.addEventListener('input', updateWeightSum);
  }

  wrap.prepend(el('label', { for: id, text: f.label }));
  wrap.append(input, el('p', { class: 'help', text: f.help }));
  return wrap;
}

/* The five scoring weights must sum to 1.0 — PipelineConfig raises otherwise.
 * Showing the running total means the user fixes it here instead of watching a
 * run die seconds after it starts. */
function updateWeightSum() {
  if (!WEIGHT_FIELDS.length) return;
  const total = WEIGHT_FIELDS.reduce((a, i) => a + (parseFloat(i.value) || 0), 0);
  const ok = Math.abs(total - 1.0) <= 0.001;
  let note = $('#weight-sum');
  if (!note) {
    note = el('p', { class: 'help', id: 'weight-sum' });
    WEIGHT_FIELDS[WEIGHT_FIELDS.length - 1].closest('.group').append(note);
  }
  note.innerHTML = 'Weights total <span class="weight-sum ' + (ok ? 'good' : 'bad') +
    '">' + total.toFixed(2) + '</span>' + (ok ? '' : ' — must add up to 1.00.');
}

$('#genes').addEventListener('input', updateGeneCount);

/* Mirrors parse_gene_list() in webapp/runner.py. Comments are dropped a line at
 * a time before splitting: splitting first turns "# a comment" into two ordinary
 * tokens, and only the bare "#" would still look like a comment — so the count
 * shown would exceed the number of genes actually run. */
function countGenes(raw) {
  const seen = new Set();
  for (const line of (raw || '').split('\n')) {
    if (line.trim().startsWith('#')) continue;
    for (const token of line.split(/[\s,]+/)) {
      if (token.trim()) seen.add(token.trim().toUpperCase());
    }
  }
  return seen.size;
}

function updateGeneCount() {
  const n = countGenes($('#genes').value);
  $('#gene-count').textContent = n ? `${n} gene${n === 1 ? '' : 's'}` : '';
}

/* Only settings the user actually changed are sent, so anything untouched keeps
 * falling through to .env and the pipeline's own defaults. */
function collectOverrides() {
  const out = { disease_context: $('#disease_context').value.trim() };
  document.querySelectorAll('[data-name]').forEach((input) => {
    const name = input.dataset.name;
    const field = SCHEMA.fields.find((f) => f.name === name);
    if (!field || field.app_managed) return;
    const value = input.type === 'checkbox' ? String(input.checked) : input.value;
    if (value !== (SCHEMA.defaults[name] ?? '')) out[name] = value;
  });
  return out;
}

/* -------------------------------------------------------------- run start */

$('#run-btn').addEventListener('click', async () => {
  const btn = $('#run-btn');
  btn.disabled = true;
  showErrors([]);

  const response = await fetch('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ genes: $('#genes').value, overrides: collectOverrides() }),
  });
  const data = await response.json();

  if (!response.ok) {
    showErrors(data.errors || ['Could not start the run.']);
    btn.disabled = false;
    return;
  }
  enterRunView(data);
});

function showErrors(messages) {
  const box = $('#form-errors');
  box.innerHTML = '';
  if (!messages.length) { box.hidden = true; return; }
  box.append(el('strong', { text: 'Please fix the following:' }));
  const list = el('ul');
  messages.forEach((m) => list.append(el('li', { text: m })));
  box.append(list);
  box.hidden = false;
}

/* ----------------------------------------------------------- run progress */

function enterRunView(state) {
  CURRENT_RUN = state.run_id;
  $('#setup').hidden = true;
  $('#progress').hidden = false;
  $('#result').hidden = true;
  $('#cancel-btn').hidden = false;
  $('#cancel-btn').disabled = false;
  $('#progress-title').textContent = 'Running analysis…';
  $('#log').textContent = '';
  renderStatus(state);
  openStream();
}

function openStream() {
  if (STREAM) STREAM.close();
  STREAM = new EventSource('/api/run/stream');
  const log = $('#log');

  STREAM.addEventListener('log', (event) => {
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.textContent += JSON.parse(event.data).line + '\n';
    if (atBottom) log.scrollTop = log.scrollHeight;
  });
  STREAM.addEventListener('status', (event) => renderStatus(JSON.parse(event.data)));
  STREAM.addEventListener('end', () => {
    STREAM.close();
    STREAM = null;
    fetch('/api/run/status').then((r) => r.json()).then(finishRun);
  });
  STREAM.onerror = () => { /* server went away; the status poll below covers it */ };
}

const MARKS = { done: '✓', cached: '✓', failed: '✕', cancelled: '✕', running: '●', queued: '○' };
const LABELS = { done: 'done', cached: 'from cache', failed: 'failed',
                 cancelled: 'cancelled', running: 'working…', queued: 'queued' };

function renderStatus(state) {
  if (!state || !state.genes) return;
  const pct = state.total ? Math.round((state.done / state.total) * 100) : 0;
  $('#bar-fill').style.width = pct + '%';
  $('#progress-count').textContent = `${state.done} of ${state.total} genes complete`;
  $('#elapsed').textContent = formatDuration(state.elapsed);

  const list = $('#gene-list');
  list.innerHTML = '';
  state.genes.forEach((gene) => {
    const status = state.gene_status[gene] || 'queued';
    list.append(el('li', { class: status },
      el('span', { class: 'mark', text: MARKS[status] || '○' }),
      el('span', { text: gene }),
      el('span', { class: 'state', text: LABELS[status] || status })
    ));
  });
}

function finishRun(state) {
  renderStatus(state);
  // Nothing left to cancel; the per-gene list and log stay visible because they
  // are how you find out what happened, but this card no longer states the
  // outcome — the result card below does, and saying it twice reads as a bug.
  $('#cancel-btn').hidden = true;
  $('#progress-title').textContent = 'Per-gene detail';

  const failed = state.status === 'failed';
  const cancelled = state.status === 'cancelled';

  $('#result').hidden = false;
  $('#result-title').textContent = failed ? 'The run did not finish'
    : cancelled ? 'Run cancelled' : 'Analysis complete';

  const note = $('#result-note');
  if (state.report_ready) {
    note.textContent = cancelled
      ? 'Partial results were written before the run stopped.'
      : `Finished in ${formatDuration(state.elapsed)}.`;
  } else {
    note.textContent = (state.error || 'No report was produced.') +
      ' Open the detailed log above to see what happened.';
  }

  const report = $('#open-report');
  report.href = `/api/runs/${state.run_id}/report`;
  report.hidden = !state.report_ready;
  $('#download-zip').href = `/api/runs/${state.run_id}/download`;
  loadFiles(state.run_id);
}

async function loadFiles(runId) {
  const { files } = await (await fetch(`/api/runs/${runId}/files`)).json();
  const list = $('#file-list');
  list.innerHTML = '';
  files.forEach((f) => list.append(el('li',
    {},
    el('a', { href: `/api/runs/${runId}/download/${f.name}`, text: f.name }),
    el('span', { class: 'size', text: formatSize(f.size) })
  )));
}

$('#cancel-btn').addEventListener('click', async () => {
  $('#cancel-btn').disabled = true;
  await fetch('/api/run/cancel', { method: 'POST' });
});

$('#new-run-btn').addEventListener('click', () => {
  $('#progress').hidden = true;
  $('#setup').hidden = false;
  $('#run-btn').disabled = false;
});

/* ---------------------------------------------------------------- history */

async function loadHistory() {
  const { runs } = await (await fetch('/api/runs')).json();
  const box = $('#history-list');
  box.innerHTML = '';
  if (!runs.length) {
    box.append(el('p', { class: 'help', text: 'No runs yet.' }));
    return;
  }
  runs.forEach((r) => {
    const genes = r.genes.length ? r.genes.join(', ')
      : `${r.gene_count} gene${r.gene_count === 1 ? '' : 's'}`;
    const bits = [r.disease_context || 'unknown context', genes];
    if (r.duration) bits.push(formatDuration(r.duration));
    if (r.extraction_model) bits.push(r.extraction_model);

    const buttons = el('div', { class: 'buttons' });
    if (r.has_report) {
      buttons.append(el('a', {
        class: 'button primary', target: '_blank', rel: 'noopener',
        href: `/api/runs/${r.run_id}/report`, text: 'Open report',
      }));
    }
    buttons.append(el('a', {
      class: 'button', href: `/api/runs/${r.run_id}/download`, text: 'Download',
    }));

    box.append(el('div', { class: 'run-row' },
      el('span', { class: 'when', text: r.started }),
      el('span', { class: 'status ' + r.status, text: r.status }),
      el('span', { class: 'meta', text: bits.join(' · ') }),
      buttons
    ));
  });
}

/* ------------------------------------------------------------------- quit */

$('#quit-btn').addEventListener('click', async () => {
  if (!confirm('Stop BioAnnot? Any open reports stay downloadable from disk.')) return;
  const response = await fetch('/api/quit', { method: 'POST' });
  if (response.ok) {
    document.body.innerHTML =
      '<main><div class="card"><h2>BioAnnot has stopped</h2>' +
      '<p class="help">You can close this tab. Start it again from the ' +
      'BioAnnot icon.</p></div></main>';
  } else {
    const data = await response.json();
    alert((data.errors || ['Could not stop the server.'])[0]);
  }
});

/* ----------------------------------------------------------------- format */

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined) return '';
  const s = Math.round(seconds);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/* --------------------------------------------------------------- startup */

/* Reattach to a run already in flight — e.g. the tab was closed and reopened,
 * or the page was refreshed mid-run. A run that has already finished is left in
 * the Past runs tab instead: opening the app should offer a new analysis, not
 * replay the last one as though it just happened. */
async function init() {
  await loadSchema();
  const state = await (await fetch('/api/run/status')).json();
  if (state.status === 'running') enterRunView(state);
}

init();
