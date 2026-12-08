'use strict';

const element = (id) => document.getElementById(id);
const methods = { subspace: 'SubspaceAD', patchcore: 'PatchCore' };
const categories = { bottle: '瓶身', screw: '螺絲', metal_nut: '金屬螺帽', capsule: '膠囊' };
const defects = {
  good: '正常', normal: '正常', none: '正常', broken_large: '大破損', broken_small: '小破損',
  contamination: '污染', scratch: '刮痕', scratch_head: '頭部刮痕', scratch_neck: '頸部刮痕',
  scratch_body: '本體刮痕', crack: '裂痕', color: '異色', combined: '複合瑕疵', bent: '彎折',
  flip: '翻面', faulty_imprint: '印字不良', poke: '戳傷', squeeze: '擠壓', thread_side: '側螺紋瑕疵',
  thread_top: '頂部螺紋瑕疵', missing: '缺件', dent: '凹痕', hole: '破洞', stain: '污漬',
};
const views = { inspection: '檢測工作台', experiments: '實驗比較', history: '檢測紀錄' };
const modelColors = { subspace: '#2f7154', patchcore: '#b77134' };
const pageSize = 12;
const state = {
  online: false, bootstrapping: false, ready: false, samples: [], selectedSample: null, file: null,
  fileUrl: null, sampleRequest: 0, samplesLoading: false, result: null, layer: 'overlay', busy: false,
  resource: {}, history: [], currentView: 'inspection', physicalEventId: null, awaitingPhysicalResult: false,
  rows: [], pareto: [], filteredRows: [], plotPoints: [], chartRows: [], chartPareto: [], page: 0,
  benchmarksLoaded: false, benchmarksLoading: false, benchmarkError: false, paretoGroup: null,
};

async function request(url, options = {}) {
  const response = await fetch(url, { signal: AbortSignal.timeout(180_000), ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((issue) => issue.msg).join('，') : body.detail;
    throw new Error(typeof detail === 'string' ? detail : `請求失敗（${response.status}）`);
  }
  return body;
}

function setText(id, text) {
  element(id).textContent = text;
}

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function valueOf(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string' || value.trim() === '') return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function decimal(value, digits = 2) {
  const number = valueOf(value);
  return number === null ? '—' : number.toFixed(digits);
}

function signedScore(value) {
  const number = valueOf(value);
  if (number === null) return '—';
  return Math.abs(number) > 0 && (Math.abs(number) < 0.001 || Math.abs(number) >= 1000)
    ? number.toExponential(2) : number.toFixed(3);
}

function bytesParts(value) {
  let number = valueOf(value);
  if (number === null || number < 0) return ['—', ''];
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let index = 0;
  while (number >= 1024 && index < units.length - 1) { number /= 1024; index++; }
  return [number.toFixed(index === 0 || number >= 100 ? 0 : 1), units[index]];
}

function latencyParts(value) {
  const number = valueOf(value);
  if (number === null) return ['—', ''];
  return number >= 1000 ? [(number / 1000).toFixed(2), 's'] : [number.toFixed(number < 10 ? 2 : 1), 'ms'];
}

function combine(parts) {
  return parts.filter(Boolean).join(' ');
}

function setMetric(id, parts) {
  const [amount, unit] = parts;
  const node = element(id);
  node.replaceChildren(document.createTextNode(amount));
  if (unit) node.append(' ', make('small', unit));
}

function categoryName(category) { return categories[category] || category || '—'; }
function methodName(method) { return methods[method] || method || '—'; }

function sampleName(sample) {
  if (!sample) return '—';
  if (sample.defect && defects[sample.defect]) return defects[sample.defect];
  if (sample.is_anomaly === false) return '正常';
  return sample.label || sample.defect || sample.id;
}

function imageSource(value) {
  if (typeof value !== 'string' || !value) return '';
  if (/^data:image\/(png|jpeg|webp|gif);base64,/i.test(value)) return value;
  if (value.startsWith('blob:')) return value;
  try {
    const url = new URL(value, location.href);
    return url.origin === location.origin ? url.href : '';
  } catch { return ''; }
}

function setImage(id, source) {
  const node = element(id);
  const url = imageSource(source);
  node.hidden = !url;
  if (url) node.src = url;
  else node.removeAttribute('src');
}

function setFeedback(message = '', error = false) {
  const node = element('form-feedback');
  node.dataset.state = error ? 'error' : '';
  node.textContent = message;
}

function setNotice(id, message = '', mode = '') {
  const node = element(id);
  node.dataset.mode = mode;
  node.textContent = message;
  node.hidden = !message;
}

function showHardware(result = {}) {
  const hardware = result.hardware || {};
  const device = typeof hardware === 'object' ? (hardware.device || hardware.accelerator) : hardware;
  const platform = typeof hardware === 'object' ? (hardware.platform || hardware.name) : '';
  const expressDevice = device ? String(device).toUpperCase() : '執行節點';
  setText('edge-device', device ? `${expressDevice} 推論` : expressDevice);
  setText('edge-platform', platform || '已連線');
  element('edge-platform').title = platform || '已連線';
  setText('resource-device', device ? expressDevice : '—');
  const esp = result.esp32 || {};
  const espStatus = element('esp-status');
  espStatus.dataset.connected = String(Boolean(esp.connected));
  espStatus.querySelector('span').textContent = esp.connected ? '已連線' : '未連線';
  espStatus.title = esp.connected && esp.last_trigger ? `最近觸發 ${formatTime(esp.last_trigger)}` : 'ESP32 連線狀態';
}

function setService(online) {
  element('service-status').dataset.state = online ? 'ready' : 'error';
  setText('service-label', online ? '推論服務就緒' : '服務未連線');
}

function updateResources(resources = {}) {
  const cpu = valueOf(resources.cpu_percent);
  const memory = valueOf(resources.memory_mb);
  setText('resource-cpu', cpu === null ? '—' : `${cpu.toFixed(1)}%`);
  setText('resource-memory', memory === null ? '—' : `${memory.toFixed(1)} MiB`);
}

function updateMode(status) {
  const demo = status.mode === 'demo' || status.demo;
  const pill = element('data-mode');
  pill.hidden = false;
  pill.dataset.mode = demo ? 'demo' : 'mvtec';
  pill.querySelector('span').textContent = demo ? '合成資料展示' : 'MVTec AD';
  pill.title = demo ? '合成樣本搭配展示用特徵，適用於操作示範' : '目前使用 MVTec AD 產品影像';
}

function appendOption(select, value, text) {
  const option = make('option', text);
  option.value = value;
  select.append(option);
}

async function initialize(status) {
  if (state.ready || state.bootstrapping) return;
  const classes = Array.isArray(status.classes) ? status.classes : [];
  const select = element('category-select');
  if (!classes.length) {
    select.replaceChildren();
    appendOption(select, '', '沒有產品類別');
    setNotice('notice', '目前沒有可用的產品類別。');
    return;
  }
  state.bootstrapping = true;
  try {
    select.replaceChildren();
    for (const category of classes) appendOption(select, category, categoryName(category));
    select.value = classes.includes('bottle') ? 'bottle' : classes[0];
    const supportedMethods = Array.isArray(status.methods) && status.methods.length ? status.methods : Object.keys(methods);
    for (const radio of element('inspection-form').querySelectorAll('input[name="method"]')) {
      radio.disabled = !supportedMethods.includes(radio.value);
      radio.closest('label').hidden = radio.disabled;
    }
    const firstMethod = [...element('inspection-form').querySelectorAll('input[name="method"]')].find((radio) => !radio.disabled);
    if (!element('inspection-form').querySelector('input[name="method"]:checked:not(:disabled)') && firstMethod) firstMethod.checked = true;
    await loadSamples(select.value, true);
    state.ready = true;
    updateControls();
    if (state.selectedSample && firstMethod) await inspect();
  } finally {
    state.bootstrapping = false;
  }
}

async function checkStatus() {
  try {
    const result = await request('/api/status', { signal: AbortSignal.timeout(10_000) });
    const wasOffline = !state.online;
    state.online = true;
    state.resource = result.resource || {};
    setService(true);
    showHardware(result);
    updateResources(state.resource);
    updateMode(result);
    if (wasOffline) setNotice('notice');
    await initialize(result);
    updateControls();
    const physical = result.esp32?.last_result;
    if (physical?.source === 'esp32' && physical.inspection_id && physical.inspection_id !== state.physicalEventId && !state.awaitingPhysicalResult && !state.busy) {
      state.awaitingPhysicalResult = true;
      try {
        const latest = await request('/api/events/latest', { signal: AbortSignal.timeout(8_000) });
        if (latest && typeof latest.score === 'number' && !state.busy) {
          state.physicalEventId = latest.inspection_id || physical.inspection_id;
          const name = `ESP32${latest.sample_id ? ` · ${latest.sample_id}` : ''}`;
          showResult(latest, name);
          remember(latest, name);
          setFeedback('已收到 ESP32 的檢測結果。');
        }
      } catch {
        // The event can still be in flight. Check again on the next status refresh.
      } finally {
        state.awaitingPhysicalResult = false;
      }
    }
  } catch {
    state.online = false;
    setService(false);
    setNotice('notice', '目前無法連上推論服務。工作台會自動重新連線。');
    updateControls();
  }
}

function updateControls() {
  const form = element('inspection-form');
  const available = state.online && state.ready && !state.busy && !state.samplesLoading;
  const allowInspect = available && (state.selectedSample || state.file) && form.elements.method.value;
  element('category-select').disabled = !available;
  element('shot-select').disabled = state.busy;
  element('file-input').disabled = !available;
  element('inspect-button').disabled = !allowInspect;
  element('trigger-button').disabled = !allowInspect || Boolean(state.file);
  for (const radio of form.querySelectorAll('input[name="method"]')) radio.disabled = state.busy || radio.closest('label').hidden;
  for (const button of element('sample-list').querySelectorAll('button')) button.disabled = !available;
  element('visual-panel').setAttribute('aria-busy', String(state.busy));
  element('inspect-button').querySelector('span').textContent = state.busy ? '檢測中…' : '開始檢測';
}

function clearFileSelection() {
  element('file-input').value = '';
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.fileUrl = null;
  state.file = null;
  element('upload-control').dataset.selected = 'false';
  setText('file-label', '上傳自訂影像');
}

function refreshSampleSelection() {
  for (const button of element('sample-list').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(!state.file && state.selectedSample && button.dataset.sampleId === String(state.selectedSample.id)));
  }
}

async function loadSamples(category, chooseAnomaly = false) {
  const requestId = ++state.sampleRequest;
  const list = element('sample-list');
  state.samplesLoading = true;
  state.samples = [];
  state.selectedSample = null;
  clearFileSelection();
  setText('sample-count', '');
  list.replaceChildren(make('span', '正在讀取樣本…', 'empty-inline'));
  setFeedback();
  showSelection();
  updateControls();
  try {
    const result = await request(`/api/samples?${new URLSearchParams({ category })}`, { signal: AbortSignal.timeout(20_000) });
    if (requestId !== state.sampleRequest) return;
    state.samples = Array.isArray(result.samples) ? result.samples : [];
    state.selectedSample = (chooseAnomaly && state.samples.find((sample) => sample.is_anomaly === true)) || state.samples[0] || null;
    renderSamples();
    showSelection();
  } catch (error) {
    if (requestId !== state.sampleRequest) return;
    const retry = make('button', '重新讀取測試樣本', 'button outline sample-retry');
    retry.type = 'button';
    retry.addEventListener('click', () => void loadSamples(category, chooseAnomaly));
    list.replaceChildren(retry);
    setFeedback(error.message, true);
  } finally {
    if (requestId === state.sampleRequest) {
      state.samplesLoading = false;
      updateControls();
    }
  }
}

function renderSamples() {
  const list = element('sample-list');
  list.replaceChildren();
  if (!state.samples.length) {
    list.append(make('span', '此類別沒有預設影像，可上傳自訂影像。', 'empty-inline'));
    return;
  }
  setText('sample-count', `${state.samples.length} 張`);
  for (const sample of state.samples) {
    const name = sampleName(sample);
    const button = make('button', undefined, 'sample-option');
    button.type = 'button';
    button.dataset.sampleId = String(sample.id);
    button.title = sample.label || name;
    button.setAttribute('aria-label', `${name}樣本 ${sample.label || sample.id}`);
    const image = make('img');
    image.alt = '';
    image.loading = 'lazy';
    const url = imageSource(sample.url);
    if (url) image.src = url;
    button.append(image, make('span', name));
    button.addEventListener('click', () => {
      clearFileSelection();
      state.selectedSample = sample;
      refreshSampleSelection();
      showSelection();
      setFeedback();
      updateControls();
    });
    list.append(button);
  }
  refreshSampleSelection();
}

function showSelection() {
  state.result = null;
  const image = state.fileUrl || state.selectedSample?.url;
  const name = state.file?.name || (state.selectedSample ? sampleName(state.selectedSample) : '');
  setImage('input-image', image);
  setImage('heat-image');
  setText('visual-meta', name ? `已選取 ${name}` : '完成檢測後顯示影像與異常區域');
  element('show-overlay').disabled = true;
  element('show-heatmap').disabled = true;
  setMetric('metric-score', ['—', '']);
  setMetric('metric-latency', ['—', '']);
  setMetric('metric-feature', ['—', '']);
  setText('metric-threshold', '門檻 —');
  setText('metric-e2e', '端到端 —');
  setText('metric-model', '模型大小 —');
  element('metric-result').hidden = true;
  for (const id of ['resource-backbone', 'resource-scoring', 'resource-postprocess', 'resource-display']) setText(id, '—');
}

function setLayer(layer) {
  state.layer = layer;
  element('show-overlay').setAttribute('aria-pressed', String(layer === 'overlay'));
  element('show-heatmap').setAttribute('aria-pressed', String(layer === 'heatmap'));
  if (!state.result) return;
  setImage('heat-image', state.result[layer] || state.result.heatmap || state.result.overlay);
}

function resultLabel(node, isAnomaly) {
  node.hidden = typeof isAnomaly !== 'boolean';
  node.dataset.state = isAnomaly ? 'anomaly' : 'normal';
  node.textContent = isAnomaly ? '偵測異常' : '正常';
}

function showResult(result, sample) {
  state.result = result;
  const timings = result.timings || {};
  const resources = result.resources || {};
  const resolution = result.resolution ? ` · ${result.resolution} px` : '';
  const label = [sample, categoryName(result.category), methodName(result.method), result.shot ? `${result.shot}-shot` : ''].filter(Boolean).join(' · ');
  setText('visual-meta', `${label}${resolution}`);
  setImage('input-image', result.image || state.fileUrl || state.selectedSample?.url);
  element('show-overlay').disabled = !result.overlay;
  element('show-heatmap').disabled = !result.heatmap;
  setLayer(state.layer);
  setMetric('metric-score', [signedScore(result.score), '']);
  setMetric('metric-latency', latencyParts(timings.inference_ms));
  setMetric('metric-feature', bytesParts(resources.feature_bytes));
  setText('metric-threshold', `門檻 ${signedScore(result.threshold)}`);
  setText('metric-e2e', `端到端 ${combine(latencyParts(timings.e2e_ms))}`);
  setText('metric-model', `模型大小 ${combine(bytesParts(resources.model_bytes))}`);
  resultLabel(element('metric-result'), result.is_anomaly);
  setText('resource-backbone', combine(latencyParts(timings.backbone_ms)));
  setText('resource-scoring', combine(latencyParts(timings.scoring_ms)));
  setText('resource-postprocess', combine(latencyParts(timings.postprocess_ms)));
  setText('resource-display', combine(latencyParts(timings.display_ms)));
  updateResources({ ...state.resource, ...resources });
}

async function inspect(fromTrigger = false) {
  const form = element('inspection-form');
  if (state.busy || !state.online || !state.ready || !(state.selectedSample || state.file)) return;
  const category = form.elements.category.value;
  const method = form.elements.method.value;
  const shot = Number(form.elements.shot.value);
  if (!method || !category) return;
  const sample = state.file?.name || sampleName(state.selectedSample);
  state.busy = true;
  updateControls();
  setFeedback(fromTrigger ? '正在模擬 ESP32 觸發…' : '正在執行影像檢測…');
  try {
    let result;
    if (state.file && !fromTrigger) {
      const query = new URLSearchParams({ category, method, shot });
      result = await request(`/api/inspect-upload?${query}`, { method: 'POST', body: state.file, headers: { 'Content-Type': state.file.type || 'application/octet-stream' } });
    } else {
      result = await request(fromTrigger ? '/api/trigger' : '/api/inspect', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ category, method, shot, sample_id: state.selectedSample.id }),
      });
    }
    if (valueOf(result.score) === null) throw new Error('服務未回傳有效的檢測分數。');
    showResult(result, sample);
    remember(result, sample);
    setFeedback(fromTrigger ? '模擬觸發完成。' : `檢測完成 · ${result.is_anomaly ? '偵測異常' : '正常'}`);
  } catch (error) {
    setFeedback(`檢測失敗。${error.message}`, true);
  } finally {
    state.busy = false;
    updateControls();
  }
}

function formatTime(timestamp) {
  const date = new Date(timestamp || Date.now());
  if (Number.isNaN(date.getTime())) return String(timestamp || '—');
  return new Intl.DateTimeFormat('zh-TW', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(date);
}

function remember(result, sample) {
  state.history.unshift({ result, sample });
  state.history.length = Math.min(state.history.length, 20);
  const count = element('history-count');
  count.hidden = false;
  count.textContent = state.history.length;
  if (state.currentView === 'history') renderHistory();
}

function addCell(row, title, subtitle) {
  const cell = make('td');
  if (subtitle !== undefined && subtitle !== '') cell.append(make('strong', title), make('small', subtitle));
  else cell.textContent = title;
  row.append(cell);
  return cell;
}

function renderHistory() {
  const body = element('history-table');
  const hasHistory = state.history.length > 0;
  element('history-empty').hidden = hasHistory;
  element('history-table-wrap').hidden = !hasHistory;
  body.replaceChildren();
  for (const item of state.history) {
    const { result, sample } = item;
    const row = make('tr');
    addCell(row, formatTime(result.timestamp));
    addCell(row, categoryName(result.category), sample);
    addCell(row, methodName(result.method), result.shot ? `${result.shot}-shot` : '');
    const badge = make('span', undefined, 'result-pill');
    resultLabel(badge, result.is_anomaly);
    addCell(row, '').append(badge);
    addCell(row, signedScore(result.score));
    addCell(row, combine(latencyParts(result.timings?.inference_ms)));
    const button = make('button', '查看結果', 'table-action');
    button.type = 'button';
    button.addEventListener('click', () => {
      showResult(result, sample);
      setFeedback('正在查看先前的檢測結果。');
      location.hash = 'inspection';
    });
    addCell(row, '').append(button);
    body.append(row);
  }
}

function useLocation() {
  if (location.hash === '#main-content') return;
  const name = location.hash.slice(1);
  const view = Object.hasOwn(views, name) ? name : 'inspection';
  state.currentView = view;
  for (const available of Object.keys(views)) element(available).hidden = available !== view;
  for (const link of document.querySelectorAll('.nav-list a')) {
    if (link.dataset.view === view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  setText('current-view', views[view]);
  document.title = `${views[view]} | EdgeInspect`;
  if (view === 'experiments') {
    if (!state.benchmarksLoaded) void loadBenchmarks();
    else renderBenchmarks();
  }
  if (view === 'history') renderHistory();
  window.scrollTo(0, 0);
}

function rowMode(row) {
  const mode = row.data_mode || row.mode || row.dataset;
  if (mode === 'demo' || mode === 'synthetic') return 'synthetic';
  if (mode === 'mvtec' || mode === 'mvtec_ad') return 'mvtec';
  return 'unknown';
}

function rowHardware(row) {
  if (row.hardware && typeof row.hardware === 'object') return row.hardware.platform || row.hardware.name || row.device || '未標記';
  return row.hardware || row.device || '未標記';
}

function rowMethod(row) {
  const raw = String(row.method || '').toLowerCase();
  if (raw.includes('subspace')) return 'subspace';
  if (raw.includes('patchcore')) return 'patchcore';
  return row.method;
}

function rowExperiments(row) {
  const values = row.experiments || row.experiment || [];
  return Array.isArray(values) ? values : String(values).split(',');
}

function benchmarkConfig(row) {
  const parts = [row.backbone];
  if (row.resolution) parts.push(`${row.resolution}px`);
  if (row.rank === 0) parts.push('99% 變異');
  if (row.rank > 0) parts.push(`rank ${row.rank}`);
  if (row.coreset != null) parts.push(`coreset ${row.coreset}`);
  return parts.filter(Boolean).join(' · ');
}

function paretoGroupKey(row) {
  return JSON.stringify([row.comparison_group, rowMode(row), rowHardware(row), row.device, row.suite, row.shots,
    row.test_scope, row.max_test_per_label, row.pixel_grid, row.calibration_count, row.categories, row.seeds]);
}

function testScope(row) {
  if (row.test_scope === 'full') return '完整測試集';
  if (row.max_test_per_label) return `正常與異常各最多 ${row.max_test_per_label} 張`;
  return row.test_scope || '—';
}

function paretoGroupLabel(row) {
  const coverage = `${row.categories?.length ?? 0} 類 · ${row.seeds?.length ?? 0} 組種子`;
  return `${rowHardware(row)} · ${row.shots}-shot · ${testScope(row)} · ${coverage} · #${row.comparison_group}`;
}

function replaceOptions(id, entries, placeholder, defaultValue = '') {
  const select = element(id);
  const previous = select.value;
  select.replaceChildren();
  if (placeholder !== undefined) appendOption(select, '', placeholder);
  for (const [value, title] of entries) appendOption(select, value, title);
  if (entries.some(([value]) => String(value) === previous)) select.value = previous;
  else if (defaultValue) select.value = defaultValue;
}

function availableValues(rows, getter) {
  return [...new Set(rows.map(getter).filter(Boolean))].sort((a, b) => String(a).localeCompare(String(b)));
}

function updateBenchOptions() {
  const modes = availableValues(state.rows, rowMode);
  const labels = { mvtec: 'MVTec AD', synthetic: '合成展示資料', unknown: '來源未標記' };
  replaceOptions('benchmark-mode', modes.map((mode) => [mode, labels[mode]]), modes.length ? undefined : '目前沒有資料', modes.includes('mvtec') ? 'mvtec' : modes[0]);
  updateModeOptions();
}

function updateModeOptions() {
  const mode = element('benchmark-mode').value;
  const rows = state.rows.filter((row) => !mode || rowMode(row) === mode);
  const hardware = availableValues(rows, rowHardware);
  const categoriesPresent = availableValues(rows, (row) => row.category);
  replaceOptions('benchmark-hardware', hardware.map((name) => [name, name]), '全部硬體');
  replaceOptions('benchmark-category', categoriesPresent.map((name) => [name, categoryName(name)]), '全部類別');
}

async function loadBenchmarks() {
  if (state.benchmarksLoading) return;
  const refresh = element('refresh-experiments');
  state.benchmarksLoading = true;
  refresh.disabled = true;
  setNotice('benchmark-notice', '正在讀取實驗結果…', 'synthetic');
  try {
    const response = await request('/api/benchmarks', { signal: AbortSignal.timeout(20_000) });
    state.rows = Array.isArray(response.rows) ? response.rows : [];
    state.pareto = Array.isArray(response.pareto) ? response.pareto : [];
    state.benchmarksLoaded = true;
    state.benchmarkError = false;
    updateBenchOptions();
    state.page = 0;
    renderBenchmarks();
  } catch (error) {
    state.benchmarkError = true;
    setNotice('benchmark-notice', `無法載入實驗結果。${error.message}`);
  } finally {
    refresh.disabled = false;
    state.benchmarksLoading = false;
  }
}

function renderBenchmarks() {
  const mode = element('benchmark-mode').value;
  const hardware = element('benchmark-hardware').value;
  const method = element('benchmark-method').value;
  const category = element('benchmark-category').value;
  const experiment = element('benchmark-experiment').value;
  const sharesFilter = (row) => (!mode || rowMode(row) === mode) && (!hardware || rowHardware(row) === hardware) && (!method || rowMethod(row) === method);
  state.filteredRows = state.rows.filter((row) => sharesFilter(row) && (!category || row.category === category) && (!experiment || rowExperiments(row).includes(experiment)));
  if (!state.benchmarkError) {
    setNotice('benchmark-notice', mode === 'synthetic' ? '這些量測使用合成資料與展示用特徵，可用於驗證評估流程。' : '', mode);
  }
  const rows = state.filteredRows;
  state.chartRows = rows.filter(isPlottable);
  const candidates = state.pareto.filter((row) => row.pareto && (row.compared_configurations ?? 0) > 1 && sharesFilter(row)
    && (!experiment || rowExperiments(row).includes(experiment)) && (!category || (row.categories?.length === 1 && row.categories[0] === category)) && isPlottable(row));
  const groups = new Map();
  for (const row of candidates) {
    const key = paretoGroupKey(row);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  const groupSelect = element('pareto-group');
  groupSelect.replaceChildren();
  appendOption(groupSelect, '', '隱藏 Pareto 標記');
  for (const [key, options] of groups) appendOption(groupSelect, key, paretoGroupLabel(options[0]));
  if (state.paretoGroup !== '' && !groups.has(state.paretoGroup)) state.paretoGroup = groups.keys().next().value ?? null;
  groupSelect.value = state.paretoGroup ?? '';
  state.chartPareto = groups.get(groupSelect.value) || [];
  element('pareto-control').hidden = groups.size === 0;
  element('pareto-legend').hidden = state.chartPareto.length === 0;
  const chartReady = state.chartRows.length > 0;
  element('chart-wrap').hidden = !chartReady;
  element('chart-legend').hidden = !chartReady;
  element('chart-empty').hidden = chartReady;
  element('chart-empty').querySelector('strong').textContent = state.rows.length ? '目前篩選範圍沒有可繪製的資料' : '等待實驗結果';
  element('chart-empty').querySelector('span').textContent = state.rows.length ? '可調整上方篩選條件。' : '完成基準測試後，圖表與量測值將出現在這裡。';
  renderBenchmarkTable();
  if (chartReady) drawChart();
}

function renderBenchmarkTable() {
  const rows = state.filteredRows;
  const count = rows.length;
  const pages = Math.ceil(count / pageSize);
  const tableBody = element('benchmark-table');
  setText('benchmark-count', `${count} 筆`);
  element('benchmark-table-wrap').hidden = count === 0;
  element('benchmark-table-empty').hidden = count > 0;
  element('benchmark-pagination').hidden = pages <= 1;
  setText('benchmark-page', `${state.page + 1} / ${pages}`);
  element('benchmark-prev').disabled = state.page === 0;
  element('benchmark-next').disabled = state.page >= pages - 1;
  tableBody.replaceChildren();
  for (const entry of rows.slice(state.page * pageSize, (state.page + 1) * pageSize)) {
    const row = make('tr');
    addCell(row, methodName(rowMethod(entry)), benchmarkConfig(entry));
    addCell(row, categoryName(entry.category), rowHardware(entry));
    addCell(row, `${entry.shots ?? '—'} / ${entry.seed ?? '—'}`, rowExperiments(entry).join(' · '));
    const pixelScale = entry.pixel_grid === 'native' ? '原始解析度' : entry.pixel_grid ? `${entry.pixel_grid} × ${entry.pixel_grid}` : '';
    addCell(row, testScope(entry), pixelScale ? `像素評估 ${pixelScale}` : '');
    addCell(row, `${decimal(entry.image_auroc, 3)} / ${decimal(entry.pixel_auroc, 3)}`);
    addCell(row, `${decimal(entry.defect_recall ?? entry.recall, 3)} / ${decimal(entry.false_positive_rate ?? entry.fpr, 3)}`);
    addCell(row, `${combine(latencyParts(entry.inference_p50_ms))} / ${combine(latencyParts(entry.inference_p95_ms))}`);
    addCell(row, `${combine(latencyParts(entry.e2e_p50_ms))} / ${combine(latencyParts(entry.e2e_p95_ms))}`);
    addCell(row, `${combine(bytesParts(entry.peak_rss_bytes))} / ${combine(bytesParts(entry.feature_bytes))}`, `模型 ${combine(bytesParts(entry.model_bytes))}`);
    addCell(row, valueOf(entry.throughput_img_per_s) === null ? '—' : `${decimal(entry.throughput_img_per_s, 1)} 張/s`);
    tableBody.append(row);
  }
}

function isPlottable(row) {
  const x = valueOf(row.e2e_p95_ms);
  const y = valueOf(row.image_auroc);
  return x !== null && x >= 0 && y !== null && y >= 0 && y <= 1;
}

function drawChart() {
  const canvas = element('benchmark-chart');
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width < 70 || height < 70) return;
  const scale = Math.min(window.devicePixelRatio || 1, 3);
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext('2d');
  if (!context) return;
  context.scale(scale, scale);
  const points = [...state.chartRows, ...state.chartPareto];
  const left = width < 420 ? 52 : 64;
  const right = width - 20;
  const top = 29;
  const bottom = height - 47;
  let maxX = 0;
  let minY = 1;
  let maxMemory = 1;
  for (const row of points) {
    maxX = Math.max(maxX, Number(row.e2e_p95_ms));
    minY = Math.min(minY, Number(row.image_auroc));
    maxMemory = Math.max(maxMemory, valueOf(row.peak_rss_bytes) || 0);
  }
  maxX = (maxX || 1) * 1.06;
  const axisMinY = Math.min(0.9, Math.max(0, Math.floor((minY - 0.035) * 10) / 10));
  const x = (value) => left + Number(value) / maxX * (right - left);
  const y = (value) => bottom - (Number(value) - axisMinY) / (1 - axisMinY) * (bottom - top);
  context.lineWidth = 1;
  context.font = '11px system-ui, sans-serif';
  context.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const tick = axisMinY + (1 - axisMinY) * i / 4;
    context.beginPath();
    context.moveTo(left, y(tick));
    context.lineTo(right, y(tick));
    context.strokeStyle = i === 0 ? '#aebeb1' : '#e5ece4';
    context.stroke();
    context.textAlign = 'right';
    context.fillStyle = '#59685d';
    context.fillText(tick.toFixed(2), left - 9, y(tick));
  }
  const count = width < 420 ? 3 : 5;
  for (let i = 0; i <= count; i++) {
    const tick = maxX * i / count;
    context.beginPath();
    context.moveTo(x(tick), top);
    context.lineTo(x(tick), bottom);
    context.strokeStyle = i === 0 ? '#aebeb1' : '#eff2ee';
    context.stroke();
    context.fillStyle = '#59685d';
    context.textAlign = 'center';
    context.fillText(tick.toFixed(maxX < 5 ? 2 : maxX < 30 ? 1 : 0), x(tick), bottom + 15);
  }
  context.fillStyle = '#3b5747';
  context.font = '600 11px system-ui, sans-serif';
  context.textAlign = 'left';
  context.fillText('影像 AUROC', left, 10);
  context.textAlign = 'center';
  context.fillText('端到端 P95 延遲（ms）', (left + right) / 2, height - 10);

  state.plotPoints = [];
  for (const [series, pareto] of [[state.chartRows, false], [state.chartPareto, true]]) {
    for (const row of series) {
      const cx = x(row.e2e_p95_ms);
      const cy = y(row.image_auroc);
      const memory = valueOf(row.peak_rss_bytes) || 0;
      const radius = 3 + 6 * Math.sqrt(memory / maxMemory);
      const color = modelColors[rowMethod(row)] || '#56645b';
      context.beginPath();
      context.arc(cx, cy, radius, 0, Math.PI * 2);
      context.fillStyle = pareto ? color : `${color}80`;
      context.fill();
      if (pareto) {
        context.strokeStyle = '#17241e';
        context.lineWidth = 2;
        context.stroke();
      }
      state.plotPoints.push({ cx, cy, row, radius, pareto });
    }
  }
}

function chartPointer(event) {
  const canvas = element('benchmark-chart');
  const bounds = canvas.getBoundingClientRect();
  const left = event.clientX - bounds.left;
  const top = event.clientY - bounds.top;
  let target = null;
  let nearest = Infinity;
  for (const point of state.plotPoints) {
    const distance = Math.hypot(point.cx - left, point.cy - top);
    if (distance <= point.radius + 3 && distance <= nearest) {
      nearest = distance;
      target = point;
    }
  }
  const tooltip = element('chart-tooltip');
  tooltip.hidden = !target;
  if (!target) return;
  const row = target.row;
  tooltip.replaceChildren(
    make('strong', `${methodName(rowMethod(row))} · ${target.pareto ? 'Pareto frontier' : categoryName(row.category)}`),
    make('div', benchmarkConfig(row)),
    make('div', `${row.shots ?? '—'}-shot · ${rowHardware(row)}`),
    make('div', `AUROC ${decimal(row.image_auroc, 3)} · ${combine(latencyParts(row.e2e_p95_ms))} · ${combine(bytesParts(row.peak_rss_bytes))}`),
  );
  tooltip.style.left = `${Math.max(0, Math.min(left + 10, canvas.clientWidth - tooltip.offsetWidth - 3))}px`;
  tooltip.style.top = `${Math.max(0, top - tooltip.offsetHeight - 6)}px`;
}

function registerControls() {
  window.addEventListener('hashchange', useLocation);
  element('category-select').addEventListener('change', (event) => void loadSamples(event.target.value));
  element('file-input').addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const supported = ['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || (!file.type && /\.(jpe?g|png|webp)$/i.test(file.name));
    if (!supported || file.size > 10 * 1024 * 1024) {
      clearFileSelection();
      refreshSampleSelection();
      showSelection();
      updateControls();
      setFeedback(supported ? '檔案上限為 10 MB。' : '請選擇 PNG、JPEG 或 WebP 影像。', true);
      return;
    }
    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.file = file;
    state.fileUrl = URL.createObjectURL(file);
    element('upload-control').dataset.selected = 'true';
    setText('file-label', file.name);
    setFeedback();
    refreshSampleSelection();
    showSelection();
    updateControls();
  });
  element('inspection-form').addEventListener('submit', (event) => {
    event.preventDefault();
    void inspect();
  });
  element('trigger-button').addEventListener('click', () => void inspect(true));
  element('show-overlay').addEventListener('click', () => setLayer('overlay'));
  element('show-heatmap').addEventListener('click', () => setLayer('heatmap'));
  element('refresh-experiments').addEventListener('click', () => void loadBenchmarks());
  for (const id of ['benchmark-mode', 'benchmark-hardware', 'benchmark-method', 'benchmark-category', 'benchmark-experiment']) {
    element(id).addEventListener('change', () => {
      if (id === 'benchmark-mode') updateModeOptions();
      state.page = 0;
      renderBenchmarks();
    });
  }
  element('pareto-group').addEventListener('change', (event) => {
    state.paretoGroup = event.target.value;
    renderBenchmarks();
  });
  element('benchmark-prev').addEventListener('click', () => {
    if (state.page > 0) state.page--;
    renderBenchmarkTable();
  });
  element('benchmark-next').addEventListener('click', () => {
    if ((state.page + 1) * pageSize < state.filteredRows.length) state.page++;
    renderBenchmarkTable();
  });
  element('benchmark-chart').addEventListener('pointermove', chartPointer);
  element('benchmark-chart').addEventListener('pointerleave', () => { element('chart-tooltip').hidden = true; });
  new ResizeObserver(() => {
    if (state.currentView === 'experiments' && state.chartRows.length) drawChart();
  }).observe(element('chart-wrap'));
}

registerControls();
useLocation();
void checkStatus();
window.setInterval(() => { if (!document.hidden) void checkStatus(); }, 5000);
