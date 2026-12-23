'use strict';
const $ = (id) => document.getElementById(id);
const desktop = !!window.__PIXELFORGE_DESKTOP__;
const headers = window.__PIXELFORGE_TOKEN__
  ? { 'X-PixelForge-Token': window.__PIXELFORGE_TOKEN__ }
  : {};
const queue = new Set();
let model = 'realesrgan-x4plus';
let device,
  busy = false,
  zipping = false;
const say = (message) => ($('batchProgress').textContent = message);

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === 'string' ? body.detail : 'Request failed (' + response.status + ')',
    );
  }
  return response.json();
}

const models = {
  'realesrgan-x4plus': ['photo', 'Photo'],
  'realesrnet-x4plus': ['faithful', 'Faithful'],
  'realesrgan-x4plus-anime': ['anime', 'Anime'],
  'realesrgan-x2plus': ['clean', 'Clean'],
};

function displayModels(list) {
  const container = $('modelList');
  container.replaceChildren();
  function select(key) {
    model = key;
    for (const b of container.children) b.setAttribute('aria-pressed', b.dataset.key === model);
    $('modelDesc').textContent = list.find((m) => m.key === key)?.description || '';
  }
  for (const m of list) {
    const button = document.createElement('button');
    const [icon, label] = models[m.key] || ['photo', m.label];
    button.dataset.key = m.key;
    button.innerHTML = sprite(icon);
    button.append(label, document.createElement('small'));
    button.lastChild.textContent = m.netscale + '×';
    button.title = m.label + ' · ' + m.description;
    button.onclick = () => select(m.key);
    container.append(button);
  }
  select(model);
  syncOptions();
}

async function loadSystem() {
  $('refresh').disabled = true;
  try {
    const data = await request('/api/system');
    device = data.device;
    $('gpuBadge').textContent =
      (device.gpu_name || device.device_label) +
      (device.vram_total_mb ? ' · ' + Math.round(device.vram_total_mb / 1024) + ' GB' : '');
    $('gpuBadge').title =
      device.device_label + (device.torch_version ? ' · torch ' + device.torch_version : '');
    $('gpuBadge').className = 'online';
    $('applyRecBtn').hidden = false;
    displayModels(data.models);
  } catch {
    $('gpuBadge').title = '';
    $('gpuBadge').className = '';
    $('gpuBadge').textContent = 'Backend offline';
    $('applyRecBtn').hidden = true;
  } finally {
    $('refresh').disabled = false;
  }
}
$('refresh').onclick = loadSystem;
$('applyRecBtn').onclick = () => {
  const cuda = device.device === 'cuda';
  $('tile').value = cuda && device.vram_total_mb >= 12288 ? '512' : '256';
  $('fp16').checked = cuda;
  $('scale').value = cuda ? '4' : '2';
  $('face').checked = false;
  $('classical').checked = false;
  syncOptions();
  say('Applied settings for ' + device.device_label);
};

function syncOptions() {
  const classical = $('classical').checked;
  for (const control of document.querySelectorAll('#modelList button,#fp16,#face,#tile'))
    control.disabled = classical;
  $('quality').disabled = $('oformat').value === 'PNG';
  for (const input of document.querySelectorAll('input[type=range]')) {
    const label = input.previousElementSibling;
    label.value = input.disabled ? 'Lossless' : input.value;
    input.style.setProperty(
      '--position',
      ((input.value - input.min) / (input.max - input.min)) * 100 + '%',
    );
  }
}
document.querySelector('.options').addEventListener('input', syncOptions);

function settings() {
  const classical = $('classical').checked;
  return {
    model,
    scale: $('scale').value,
    tile: $('tile').value,
    use_fp16: !classical && $('fp16').checked,
    face_enhance: !classical && $('face').checked,
    output_format: $('oformat').value,
    jpeg_quality: $('quality').value,
    denoise: $('denoise').value,
    sharpen: $('sharpen').value,
    keep_exif: $('keepexif').checked,
    force_classical: classical,
  };
}

function updateActions() {
  $('emptyState').hidden = !!queue.size;
  $('count').textContent = queue.size;
  $('clear').disabled = busy || zipping || !queue.size;
  $('zip').disabled = busy || zipping || ![...queue].some((item) => item.result);
  $('upscaleBtn').disabled = busy || zipping;
}

function remove(item) {
  if (item.status === 'working') return;
  queue.delete(item);
  item.card.remove();
  item.image.removeAttribute('src');
  URL.revokeObjectURL(item.url);
}

function addFiles(files) {
  const fragment = document.createDocumentFragment();
  let rejected = 0;
  for (const file of files) {
    if (
      (!file.type.startsWith('image/') && !/\.(png|jpe?g|webp)$/i.test(file.name)) ||
      file.size > 50 * 1024 * 1024 ||
      !file.size
    ) {
      rejected++;
      continue;
    }
    const card = document.createElement('article');
    card.innerHTML = `<img alt="" loading="lazy" decoding="async">
      <div class="meta"><strong></strong><p></p><span></span></div>
      <button class="compare" hidden>Compare</button>
      <a hidden title="Download" download>${sprite('download')}</a>
      <button title="Remove from queue" class="remove">×</button>`;
    const image = card.querySelector('img');
    card.querySelector('.remove').setAttribute('aria-label', 'Remove ' + file.name);
    card.querySelector('a').setAttribute('aria-label', 'Download ' + file.name);
    const item = { file, card, image, url: URL.createObjectURL(file) };
    card.querySelector('strong').textContent = file.name;
    card.querySelector('strong').title = file.name;
    card.querySelector('.compare').onclick = () => showDetail(item);
    card.querySelector('.remove').onclick = () => {
      remove(item);
      updateActions();
      if (!busy) say('');
    };
    image.onload = () => {
      if (!item.result)
        card.querySelector('p').textContent = image.naturalWidth + '×' + image.naturalHeight;
    };
    image.src = item.url;
    queue.add(item);
    setStatus(item, 'queued');
    fragment.append(card);
  }
  $('queue').append(fragment);
  if (rejected) say('Skipped ' + rejected + ' empty, unsupported or oversized file(s).');
  else if (!busy) say('');
  updateActions();
}

const drop = $('drop');
drop.onclick = () => $('fileInput').click();
$('fileInput').onchange = (e) => {
  addFiles(e.target.files);
  e.target.value = '';
};
drop.ondragover = (e) => {
  e.preventDefault();
  drop.classList.add('dragging');
};
drop.ondragleave = () => drop.classList.remove('dragging');
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove('dragging');
  addFiles(e.dataTransfer.files);
};
$('clear').onclick = () => {
  if (!busy) {
    queue.forEach(remove);
    updateActions();
    say('');
  }
};

function setStatus(item, status, message = status) {
  item.status = status;
  const card = item.card;
  card.dataset.status = status;
  card.querySelector('.meta span').textContent = message;
  card.querySelector('.remove').disabled = status === 'working';
  if (!item.result) return;
  const { original, upscaled, engine, download_url, fallback_note } = item.result;
  card.querySelector('p').textContent =
    `${original.width}×${original.height} → ${upscaled.width}×${upscaled.height} · ${upscaled.mb} MB`;
  card.querySelector('.meta span').textContent = fallback_note
    ? 'Classical fallback'
    : 'Done · ' + engine.total_s + 's';
  const link = card.querySelector('a');
  link.href = download_url;
  link.hidden = card.querySelector('.compare').hidden = false;
}

$('upscaleBtn').onclick = async () => {
  if (busy || zipping) return;
  const pending = [...queue].filter((item) => !item.result);
  if (!pending.length) return say(queue.size ? 'All images are upscaled.' : 'Add images first.');
  const options = settings();
  busy = true;
  updateActions();
  let done = 0,
    failed = 0,
    fallback = 0;
  try {
    for (const item of pending) {
      if (!queue.has(item)) continue;
      say(`Processing ${done + failed + 1} of ${pending.length} · ${item.file.name}`);
      setStatus(item, 'working');
      const body = new FormData();
      body.append('file', item.file);
      for (const [k, v] of Object.entries(options)) body.append(k, v);
      try {
        const result = await request('/api/upscale', { method: 'POST', body, headers });
        if (!result?.upscaled || !result.original || !result.engine || !result.download_file) {
          throw new Error('Incomplete response from the upscaler.');
        }
        item.result = result;
        setStatus(item, 'done');
        done++;
        if (item.result.fallback_note) fallback++;
      } catch (e) {
        failed++;
        setStatus(item, 'error', e.message.slice(0, 200));
      }
    }
    say(
      done +
        ' upscaled' +
        (fallback ? ' · ' + fallback + ' used fallback' : '') +
        (failed ? ' · ' + failed + ' failed. Run again to retry.' : ''),
    );
  } finally {
    busy = false;
    updateActions();
  }
};

$('zip').onclick = async () => {
  const files = [...queue].filter((item) => item.result).map((item) => item.result.download_file);
  if (busy || !files.length || zipping) return;
  zipping = true;
  updateActions();
  try {
    const result = await request('/api/batch-zip', {
      method: 'POST',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ files }),
    });
    const link = document.createElement('a');
    link.href = result.zip_url;
    link.download = '';
    document.body.append(link);
    link.click();
    link.remove();
  } catch (e) {
    say('Could not build ZIP. ' + e.message);
  } finally {
    zipping = false;
    updateActions();
  }
};

const cmp = $('cmp');
function setComparison(pct) {
  const split = Math.max(0, Math.min(100, Math.round(pct)));
  cmp.style.setProperty('--split', split + '%');
  cmp.setAttribute('aria-valuenow', split);
}
function drag(event) {
  const bounds = cmp.getBoundingClientRect();
  setComparison(((event.clientX - bounds.left) * 100) / bounds.width);
}
cmp.onpointerdown = (e) => {
  cmp.setPointerCapture(e.pointerId);
  drag(e);
};
cmp.onpointermove = (e) => {
  if (cmp.hasPointerCapture(e.pointerId)) drag(e);
};
cmp.onkeydown = (e) => {
  const value = Number(cmp.getAttribute('aria-valuenow'));
  const change = { ArrowLeft: value - 5, ArrowRight: value + 5, Home: 0, End: 100 }[e.key];
  if (change !== undefined) {
    e.preventDefault();
    setComparison(change);
  }
};

function showDetail(item) {
  const {
    original: a,
    upscaled: b,
    settings: s,
    engine: e,
    download_url,
    preview_url,
    fallback_note,
  } = item.result;
  $('detailTitleText').textContent = a.filename;
  $('detailDownload').href = download_url;
  $('cmpBefore').src = item.url;
  $('cmpAfter').src = preview_url;
  setComparison(50);
  const table = $('detailTable');
  table.replaceChildren();
  for (const [label, value] of [
    ['Original', `${a.resolution} (${a.megapixels} MP)`],
    ['Upscaled', `${b.resolution} (${b.megapixels} MP)`],
    ['Scale', s.achieved_scale + '×'],
    ['Aspect', b.aspect],
    ['File size', a.kb + ' KB → ' + b.kb + ' KB'],
    ['Format', a.format + ' / ' + a.mode + ' → ' + b.format + ' / ' + b.mode],
    ['DPI', a.dpi + ' → ' + b.dpi],
    ['Model', e.method.startsWith('classical') ? 'Classical' : s.model_label],
    ['Engine', e.method + ' · ' + e.device_label],
    ['Time', e.inference_s + 's inference · ' + e.total_s + 's total'],
  ]) {
    const row = table.insertRow();
    row.insertCell().textContent = label;
    row.insertCell().textContent = value;
  }
  $('fallback').textContent = fallback_note || '';
  $('detailModal').showModal();
  $('detailModal').scrollTop = 0;
}
$('detailModal').onclose = () => {
  $('cmpBefore').removeAttribute('src');
  $('cmpAfter').removeAttribute('src');
};

const guide = [
  [
    'AI model',
    'Photo suits most images. Faithful invents less detail. Anime suits illustrations. Clean is native 2×. Only Photo ships with the app. Other models download on first use.',
  ],
  [
    'Scale and tile size',
    '2× doubles both dimensions. The model runs at its native scale before resizing. Smaller tiles reduce GPU memory use. Try 256 px on a 4 GB GPU, or 128 px if memory runs low.',
  ],
  [
    'Output and quality',
    'PNG is lossless. JPEG and WebP use the quality setting. PNG and WebP preserve transparency. JPEG uses a white background.',
  ],
  [
    'Denoise and sharpen',
    'Denoise softens noise. Sharpen increases edge contrast. Start at 0.2 to avoid losing texture or creating halos.',
  ],
  ['FP16 half precision', 'Reduces GPU memory use on CUDA. Ignored on CPU.'],
  [
    'Face enhance',
    'GFPGAN restores faces. It may change details and downloads additional weights on first use.',
  ],
  ['Classical mode', 'Skips AI and uses Lanczos resizing. Good for previews or slower machines.'],
  [
    'Keep EXIF',
    'Preserves embedded metadata, including location if present. Leave off when sharing publicly.',
  ],
  [
    'Queue',
    'Settings apply when you start a batch. Files added while processing wait for the next run. Completed files are skipped. Clearing only removes items from this view.',
  ],
];
function showGuide() {
  $('guideBody').replaceChildren();
  for (const [name, description] of [
    ['Device', $('gpuBadge').title || $('gpuBadge').textContent],
    ...guide,
  ]) {
    const heading = document.createElement('h3'),
      body = document.createElement('p');
    heading.textContent = name;
    body.textContent = description;
    $('guideBody').append(heading, body);
  }
  $('guideModal').showModal();
  $('guideModal').scrollTop = 0;
}
$('guide').onclick = document.querySelector('.help').onclick = showGuide;
for (const modal of document.querySelectorAll('dialog')) {
  modal.querySelector('.close').onclick = () => modal.close();
  modal.onclick = (e) => {
    const r = modal.getBoundingClientRect();
    if (
      e.target === modal &&
      (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
    )
      modal.close();
  };
}

if (desktop) {
  $('quitBtn').hidden = false;
  $('quitBtn').onclick = async () => {
    if (busy || zipping) return say('Wait for the current job to finish before quitting.');
    try {
      if (await window.pywebview?.api?.quit?.()) return;
    } catch {}
    try {
      await request('/api/shutdown', { method: 'POST', headers });
      document.body.textContent = 'PixelForge stopped. You can close this window.';
    } catch {
      say('Could not stop the server. Close the window manually.');
    }
  };
  navigator.serviceWorker
    ?.getRegistration('/')
    .then((reg) => reg?.unregister())
    .catch(() => {});
} else if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}
syncOptions();
loadSystem();
