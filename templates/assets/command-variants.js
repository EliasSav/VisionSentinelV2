/* Standalone layout studies. Extends the original Command preview only. */
const variant = document.body.dataset.variant;
const take = selector => document.querySelector(selector);
const main = take('main');
const grid = take('.dashboard-grid');
const originalSidebar = take('.sidebar');
const originalBrand = take('.sidebar .brand');
const originalNav = take('.sidebar .nav');
const previewLabel = take('.preview-bar > span');
const titles = {cinema:['COMMAND / 04','The scene comes first.','A larger field of view. Every piece of evidence within reach.'],atlas:['COMMAND / 05','Your network. In sight.','One view across the network. A closer look where it matters.'],precision:['COMMAND / 06','Clarity under pressure.','A compact workspace for deliberate, evidence-led decisions.']};
take('.intro .eyebrow').textContent=titles[variant][0]+' · INTERFACE STUDY';
take('.intro h1').textContent=titles[variant][1];
take('.intro p').textContent=titles[variant][2];
take('.preview-bar > a').href='command-collection.html';
take('.preview-bar > a').textContent='← Command collection';
previewLabel.textContent='COMMAND '+variant.toUpperCase()+' · SAMPLE DATA';
document.querySelectorAll('.brand').forEach(a=>a.href='command-collection.html');
take('.footer > span:last-child').textContent='DESIGN STUDY / '+variant.toUpperCase()+' · ILLUSTRATIVE DATA';
take('.breadcrumb').innerHTML='Command <span>/</span> <strong>'+({cinema:'Camera workspace',atlas:'Network overview',precision:'Operator console'}[variant])+'</strong>';
const smallIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="m4 14 5-5 4 4 7-8M14 5h6v6"/></svg>';
const traffic = document.createElement('section');traffic.className='panel traffic-panel';
traffic.innerHTML=`<div class="panel-heading"><div><span class="eyebrow">TRAFFIC COMPOSITION</span><h2>A pulse of the junction</h2></div><span class="tiny-tag">SAMPLE</span></div><div class="traffic-total"><strong>248</strong><div>illustrative road users<small>Example 15-minute window</small></div>${smallIcon}</div><div class="composition-bar"><i></i><i></i><i></i><i></i></div><div class="composition-legend"><span><i></i>Cars <b>186</b></span><span><i></i>Two-wheelers <b>32</b></span><span><i></i>Heavy vehicles <b>18</b></span><span><i></i>Pedestrians <b>12</b></span></div><div class="traffic-foot"><span>Counts are illustrative</span><span>Not live measurements</span></div>`;
const node = document.createElement('section');node.className='panel node-panel';
node.innerHTML=`<div class="panel-heading"><div><span class="eyebrow">EDGE INFRASTRUCTURE</span><h2>Quietly working. Locally.</h2></div><span class="dot green"></span></div><div class="node-body"><div class="node-row"><span>Inference</span><strong>On device</strong></div><div class="node-row"><span>Model service</span><strong>Illustrative status</strong></div><div class="node-row"><span>Delivery queue</span><strong>Local preview only</strong></div><div class="node-stages"><span><i></i>Observe</span><b>→</b><span><i></i>Assess</span><b>→</b><span><i></i>Review</span></div></div>`;
grid.append(traffic,node);
const switcher = document.createElement('div');switcher.className='variant-switcher';switcher.setAttribute('aria-label','Command design variations');switcher.innerHTML=`<span>THE COMMAND SERIES</span><a href="01-command.html">Original</a><a href="04-command-cinema.html" ${variant==='cinema'?'aria-current="page"':''}>Cinema</a><a href="05-command-atlas.html" ${variant==='atlas'?'aria-current="page"':''}>Atlas</a><a href="06-command-precision.html" ${variant==='precision'?'aria-current="page"':''}>Precision</a>`;
main.insertBefore(switcher,main.firstChild);
if(variant==='cinema'){
 const header = document.createElement('header');header.className='cinema-header';
 const headerLeft=document.createElement('div');headerLeft.className='cinema-header-left';headerLeft.append(originalBrand);
 header.append(headerLeft,originalNav,take('.top-tools'));
 take('.shell').before(header);take('.shell').className='cinema-shell';
 originalSidebar.remove();take('.topbar').remove();
 const incident=take('.incident-panel');const camera=take('.camera-panel');
 const stage=document.createElement('div');stage.className='cinema-stage-head';stage.innerHTML='<span><i class="dot green"></i> CAMERA WORKSPACE</span><span>01 / REPLAY STATION</span>';camera.prepend(stage);
 take('.panel-heading .source-chip')?.remove();
 const metrics=take('.metrics');main.insertBefore(metrics,take('.footer'));
 take('.incident-panel .eyebrow').textContent='CASE FILE / DEMO-014';
 take('.incident-panel h2').textContent='From signal to understanding.';
 take('.timeline-panel h2').textContent='Before. During. After.';
}
if(variant==='atlas'){
 take('.sidebar .nav-caption').textContent='CITY INTELLIGENCE';
 take('.sidebar .edge-card strong').textContent='Network node 01';
 const strip=document.createElement('div');strip.className='atlas-region';strip.innerHTML='<span class="eyebrow">SELECTED WORKSPACE</span><strong>Giroc & replay stations</strong><span class="tiny-tag">ILLUSTRATIVE NETWORK</span>';take('.intro').after(strip);
 const map=take('.map-panel');take('.map-panel h2').textContent='The network, at a glance';
 const mapView=take('.mini-map');mapView.innerHTML=`<svg class="atlas-drawing" viewBox="0 0 760 640" role="img" aria-label="Illustrative street network with three sample cameras; not a geographic map"><defs><pattern id="mapgrid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#22372b" stroke-width=".6"/></pattern><radialGradient id="mapglow"><stop stop-color="#91bd6c" stop-opacity=".1"/><stop offset="1" stop-color="#91bd6c" stop-opacity="0"/></radialGradient></defs><rect width="760" height="640" fill="#0d1815"/><rect width="760" height="640" fill="url(#mapgrid)"/><ellipse cx="370" cy="330" rx="340" ry="300" fill="url(#mapglow)"/><g class="atlas-blocks"><path d="M30 30h145v102H30ZM200 30h170v102H200ZM395 30h142v102H395ZM562 30h170v102H562ZM30 157h145v150H30ZM200 157h170v150H200ZM395 157h142v150H395ZM562 157h170v150H562ZM30 332h145v115H30ZM200 332h170v115H200ZM395 332h142v115H395ZM562 332h170v115H562ZM30 472h145v140H30ZM200 472h170v140H200ZM395 472h142v140H395ZM562 472h170v140H562Z"/></g><g class="atlas-roads"><path d="M187 0v640M383 0v640M549 0v640M0 145h760M0 320h760M0 460h760"/><path d="m0 590 760-390"/></g><path class="atlas-route" d="M187 145v175h196v140h166"/><path class="atlas-route faint" d="M383 320V145h166"/><g class="camera-coverage"><path d="m383 320 100-105 39 147Z"/><path d="m187 145-90 85 122 38Z"/></g><circle class="atlas-pulse" cx="383" cy="320" r="47"/><circle class="atlas-pulse inner" cx="383" cy="320" r="24"/><g class="atlas-marker"><circle cx="383" cy="320" r="8"/><circle cx="187" cy="145" r="7"/><circle class="lost" cx="549" cy="460" r="7"/></g><g class="atlas-map-label"><rect x="406" y="271" width="189" height="49" rx="6"/><text x="420" y="290">REPLAY STATION 01</text><text class="status" x="420" y="307">Review active · sample footage</text><rect x="59" y="78" width="178" height="44" rx="6"/><text x="71" y="97">GIROC CAMERA</text><text class="status" x="71" y="112">Placeholder · not connected</text><rect x="396" y="482" width="184" height="44" rx="6"/><text x="409" y="501">REPLAY STATION 02</text><text class="status" x="409" y="516">Source unavailable</text></g><g class="atlas-north"><path d="m700 78 9-30 9 30-9-7Z"/><text x="704" y="39">N</text></g><text class="schematic-caption" x="24" y="613">SCHEMATIC / NOT A GEOGRAPHIC MAP</text></svg><div class="atlas-map-key"><span><i class="dot green"></i>Normal</span><span><i class="dot amber"></i>Review</span><span><i class="dot muted"></i>Offline</span></div>`;
 take('.camera-panel .panel-heading .eyebrow').textContent='SELECTED CAMERA / REPLAY';
 const metrics=take('.metrics');main.insertBefore(metrics,take('.alert-banner'));
 const incident=take('.incident-panel');take('.incident-panel h2').textContent='An event worth your attention.';
}
if(variant==='precision'){
 originalSidebar.classList.add('precision-rail');
 const railTip=document.createElement('span');railTip.className='rail-word';railTip.textContent='VISION SENTINEL';originalSidebar.append(railTip);
 const statline=document.createElement('div');statline.className='precision-statline';statline.innerHTML='<span><i class="dot green"></i> LOCAL NODE</span><span>03 SOURCES</span><span>01 REVIEW</span><span>REPLAY MODE</span>';take('.intro').after(statline);
 const incident=take('.incident-panel');take('.incident-panel h2').textContent='Decision workspace';
 take('.timeline-panel h2').textContent='Signal chronology';
 const metrics=take('.metrics');main.insertBefore(metrics,take('.footer'));
 take('.map-panel h2').textContent='Camera inventory';
 const tools=document.createElement('div');tools.className='precision-tools';tools.innerHTML='<span class="tiny-tag">CASE / DEMO-014</span><span class="tiny-tag">ON-DEVICE ANALYSIS</span><span class="tiny-tag">HUMAN REVIEW</span>';take('.camera-panel .panel-heading').after(tools);
}
