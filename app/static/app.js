const $ = id => document.getElementById(id);
let task = 'segment', originalURL, lastResult, busy = false;
function clearResults() { $('results').hidden = true; $('result').hidden = true; $('resultempty').hidden = false; lastResult = null; }
function preview() {
  if (busy) return;
  clearResults();
  const file = $('image').files[0];
  if (originalURL) URL.revokeObjectURL(originalURL);
  $('original').hidden = !file; $('originalempty').hidden = !!file;
  $('filename').textContent = file ? file.name : 'No image selected';
  if (file) { originalURL = URL.createObjectURL(file); $('original').src = originalURL; }
  $('status').textContent = 'Ready when you are';
}
$('image').addEventListener('change', preview);
for (const control of document.querySelectorAll('#segoptions select, #segoptions input')) {
  control.addEventListener('change', clearResults);
}
for (const button of document.querySelectorAll('[data-task]')) button.onclick = () => {
  if (busy) return;
  task = button.dataset.task; clearResults();
  document.querySelectorAll('[data-task]').forEach(b => { b.classList.toggle('active', b === button); b.setAttribute('aria-pressed', String(b === button)); });
  $('segoptions').hidden = task !== 'segment'; $('thresholdlabel').hidden = task !== 'detect';
};
$('effect').onchange = () => { $('colorlabel').hidden = $('effect').value !== 'color'; $('bglabel').hidden = $('effect').value !== 'replace'; clearResults(); };
$('threshold').oninput = () => { $('thresholdvalue').textContent = Math.round($('threshold').value*100)+'%'; clearResults(); };
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('drag'); };
$('drop').ondragleave = () => $('drop').classList.remove('drag');
$('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('drag'); if (!busy && e.dataTransfer.files.length) { $('image').files = e.dataTransfer.files; preview(); } };
$('form').onsubmit = async e => {
  e.preventDefault(); if (busy) return;
  const data = new FormData($('form')); data.set('task', task);
  if (task !== 'segment' || $('effect').value !== 'replace') data.delete('background');
  clearResults(); busy = true;
  document.querySelectorAll('button,input,select').forEach(el => el.disabled = true);
  $('status').textContent = 'Analyzing… first use also downloads model weights.';
  try {
    const response = await fetch('/api/predict', { method:'POST', body:data });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Please check your image and settings.');
    lastResult = result; $('result').src = result.image; $('result').hidden = false; $('resultempty').hidden = true; $('results').hidden = false;
    $('download').href = result.image; $('maskdownload').hidden = !result.mask;
    if (result.mask) $('maskdownload').href = result.mask;
    $('predictions').replaceChildren();
    for (const p of result.predictions) {
      const row = document.createElement('div'); row.className = 'prediction';
      const name = document.createElement('span'); name.textContent = p.label;
      const value = document.createElement('span'); const score = p.confidence ?? p.pixel_fraction; value.textContent = (score*100).toFixed(1)+'%'+(p.pixel_fraction !== undefined ? ' pixels' : '');
      const bar = document.createElement('progress'); bar.max = 1; bar.value = score;
      row.append(name, value, bar); $('predictions').append(row);
    }
    $('note').textContent = result.training_status + '. ' + (result.foreground_found === false ? 'No supported foreground found. Try another subject preset or photo.' : result.predictions.length ? 'Confidence scores describe model predictions; they are not an accuracy guarantee.' : 'No objects above the selected confidence threshold.');
    $('status').textContent = 'Complete · '+result.seconds+'s';
  } catch (error) { $('status').textContent = error.message; }
  finally { busy = false; document.querySelectorAll('button,input,select').forEach(el => el.disabled = false); }
};
$('jsondownload').onclick = () => {
  if (!lastResult) return;
  const {image, mask, ...metadata} = lastResult;
  const url = URL.createObjectURL(new Blob([JSON.stringify(metadata,null,2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href = url; a.download = 'vision-results.json'; a.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
};
