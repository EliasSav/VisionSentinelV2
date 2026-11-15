const report = {
  id: 'VS-DEMO-014', camera: 'Replay station 01', location: 'Unknown · prerecorded footage',
  impact: '00:16.07 into replay', generated: '07 Nov 2026 · 16:52 EET',
  score: '0.78', delay: '+8.6 s', model: 'Local vision model · example', latency: '28.8 s',
  frames: [
    {file:'before', title:'Before', time:'−2.0 s', note:'Approach to the junction'},
    {file:'impact', title:'Around impact', time:'+0.0 s', note:'Estimated event window'},
    {file:'after', title:'After', time:'+2.5 s', note:'Scene after the movement change'}
  ]
};
const verdicts = {
  review: {name:'Needs human review', tone:'amber', type:'Possible collision', description:'A vehicle and cyclist approach the same area of the junction. The movement change warrants review. Compare the original clip and surrounding frames before confirming an impact.', severity:'Undetermined', count:'2 tracked road users'},
  inferred: {name:'Impact inferred', tone:'amber', type:'Possible collision', description:'The view was obstructed around the estimated event time. Changes in the visible trajectories before and after the obstruction suggest an incident. The impact itself was not observed.', severity:'Undetermined', count:'2 tracked road users'},
  verified: {name:'Verified by AI', tone:'red', type:'Suspected vehicle–cyclist collision', description:'In this example assessment, the local model flagged a possible collision in the selected sequence. The evidence is available for an operator to assess.', severity:'Moderate · AI estimate', count:'2 tracked road users'},
  rejected: {name:'Rejected by AI', tone:'muted', type:'No collision identified', description:'In this example assessment, the model found insufficient evidence of a collision. The original alert and frames remain available for review.', severity:'Not assessed', count:'2 tracked road users'}
};
const theme = document.body.dataset.theme;
const image = file => `../assets/scene-${file}.jpg`;
const emblem = '<img class="emblem" src="../assets/vision-sentinel-emblem.svg" alt="">';
const controls = `<div class="preview"><a href="index.html">← Report gallery</a><span>ILLUSTRATIVE INCIDENT · HTML PREVIEW</span><div><label for="status">Sample verdict</label><select id="status"><option value="review">Needs human review</option><option value="inferred">Impact inferred</option><option value="verified">Verified by AI</option><option value="rejected">Rejected by AI</option></select><button id="print">Print / Save as PDF</button></div></div>`;
const masthead = `<header class="masthead"><a class="brand" href="index.html">${emblem}<span>VISION SENTINEL<small>TRAFFIC INTELLIGENCE</small></span></a><span class="document-label">INCIDENT DOSSIER <b>${report.id}</b></span></header>`;
const title = `<section class="title"><div><p class="eyebrow">${theme==='dispatch'?'INCIDENT BRIEF':theme==='evidence'?'EVIDENCE REVIEW':'COMMAND / CASE FILE'}</p><h1>Road incident report</h1><p>${report.camera} <span class="separator">/</span> ${report.location}</p></div><span class="status" id="badge"></span></section>`;
const summary = `<section class="panel summary" id="assessment"><p class="eyebrow">01 / ASSESSMENT</p><h2 id="incident-type"></h2><p id="description"></p><div id="inferred-note" class="note" hidden>Occlusion note · The system inferred the event from observations before and after the obstruction.</div><div class="facts"><div><span>Estimated impact</span><strong>${report.impact}</strong></div><div><span>Local signal score</span><strong>${report.score}</strong></div><div><span>Local confirmation delay</span><strong>${report.delay}</strong></div></div></section>`;
const gallery = `<section class="panel evidence" id="evidence"><p class="eyebrow">02 / KEY FRAMES</p><h2>Evidence sequence</h2><p class="hint">Select a frame to inspect it at a larger size.</p><div class="frames">${report.frames.map(f=>`<button class="frame" data-frame="${f.file}" aria-label="Enlarge ${f.title} evidence frame"><img src="${image(f.file)}" alt="${f.note}"><span><strong>${f.title}</strong><time>${f.time}</time></span><small>${f.note}</small></button>`).join('')}</div></section>`;
const signals = `<section class="panel signals" id="signals"><p class="eyebrow">03 / DETECTION SIGNALS</p><h2>Why the alert was raised</h2><ol><li><time>−0.7 s</time><div><strong>Converging tracks</strong><p>Vehicle and cyclist tracks approach the same region.</p></div></li><li><time>+0.0 s</time><div><strong>Abrupt movement change</strong><p>The rules engine flags a change in motion near the junction.</p></div></li><li><time>+2.5 s</time><div><strong>Aftermath check</strong><p>Later frames are selected for comparison with the approach.</p></div></li></ol></section>`;
const attributes = `<section class="panel attributes" id="details"><p class="eyebrow">04 / ATTRIBUTES</p><h2>Incident details</h2><dl><dt>Camera</dt><dd>${report.camera}</dd><dt>GPS</dt><dd>Unavailable</dd><dt>Generated</dt><dd>${report.generated}</dd><dt>Vision model</dt><dd>${report.model}</dd><dt>Verification time</dt><dd>${report.latency}</dd><dt>Estimated severity</dt><dd id="severity"></dd><dt>Road users involved</dt><dd id="count"></dd><dt>People on road</dt><dd>Observed in example frames</dd><dt>Visible injuries</dt><dd>Undetermined</dd><dt>Smoke or fire</dt><dd>None visible</dd><dt>Blocked lanes</dt><dd>Undetermined</dd></dl></section>`;
const files = `<section class="panel integrity"><p class="eyebrow">05 / EVIDENCE INTEGRITY</p><h2>Evidence package</h2><div class="file-row"><code>clip.mp4</code><span>Buffered footage</span></div><div class="file-row"><code>incident.json</code><span>Structured incident data</span></div><div class="file-row"><code>alert.cap.xml</code><span>Machine-readable alert</span></div><div class="file-row"><code>manifest.sha256</code><span>File checksum manifest</span></div><p class="hint">Illustrative file list · No clip or checksum is generated by this preview.</p></section>`;
const footer = `<footer><span>VISION SENTINEL / ${report.id}</span><span>DESIGN PREVIEW · SAMPLE DATA</span></footer>`;
const layouts = {
  command: `${masthead}${title}<nav class="jump" aria-label="Report sections"><a href="#assessment">01 Assessment</a><a href="#evidence">02 Evidence</a><a href="#signals">03 Signals</a><a href="#details">04 Details</a></nav><div class="layout command-grid">${summary}${attributes}${gallery}${signals}${files}</div>${footer}`,
  dispatch: `${masthead}${title}<div class="layout dispatch-grid">${summary}${attributes}${signals}${gallery}${files}</div>${footer}`,
  evidence: `${masthead}${title}<div class="layout evidence-grid">${gallery}${summary}${signals}${attributes}${files}</div>${footer}`
};
document.body.innerHTML = controls + `<main>${layouts[theme]}</main><dialog id="frame-dialog" aria-labelledby="frame-title"><div class="dialog-head"><h2 id="frame-title"></h2><button id="close-frame" aria-label="Close enlarged frame">×</button></div><img id="large-frame" alt=""><p id="frame-caption"></p></dialog>`;
const find = id => document.getElementById(id);
function showVerdict(key) {
  const verdict = verdicts[key];
  document.body.dataset.tone = verdict.tone;
  find('badge').textContent = verdict.name;
  find('incident-type').textContent = verdict.type;
  find('description').textContent = verdict.description;
  find('severity').textContent = verdict.severity;
  find('count').textContent = verdict.count;
  find('inferred-note').hidden = key !== 'inferred';
}
find('status').addEventListener('change', event => showVerdict(event.target.value));
find('print').addEventListener('click', () => window.print());
const dialog = find('frame-dialog');
document.querySelectorAll('[data-frame]').forEach(button => {
  button.addEventListener('click', () => {
    const frame = report.frames.find(item => item.file === button.dataset.frame);
    find('frame-title').textContent = `${frame.title} · ${frame.time}`;
    find('large-frame').src = image(frame.file);
    find('large-frame').alt = frame.note;
    find('frame-caption').textContent = `${frame.note} · Prerecorded example`;
    dialog.showModal();
  });
});
find('close-frame').addEventListener('click', () => dialog.close());
showVerdict(find('status').value);
