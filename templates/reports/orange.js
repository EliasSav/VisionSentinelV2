const direction = document.body.dataset.orange;
const labels = {
  ember: ['EMBER / INCIDENT INTELLIGENCE', 'Every detail. In focus.'],
  paper: ['FIELD REPORT / VISION SENTINEL', 'A clear record of the event.'],
  signal: ['SIGNAL / OPERATOR DOSSIER', 'Reconstruct the moment.']
};
const select = selector => document.querySelector(selector);
select('.preview > a').href = 'orange-collection.html';
select('.preview > a').textContent = '← Orange collection';
select('.preview > span').textContent = 'ORANGE SERIES / '+direction.toUpperCase()+' · SAMPLE DATA';
select('.title .eyebrow').textContent = labels[direction][0];
select('.title h1').textContent = labels[direction][1];
document.querySelectorAll('.emblem').forEach(element => {
  element.src = 'orange-emblem.svg';
});
select('.brand').href = 'orange-collection.html';
const links = document.createElement('nav');
links.className = 'orange-switcher';
links.setAttribute('aria-label', 'Report designs');
links.innerHTML = '<span>REPORT STUDIES / 04—06</span><a href="04-ember.html">Ember</a><a href="05-paper.html">Paper</a><a href="06-signal.html">Signal</a>';
links.querySelector('a[href="0'+({ember:4,paper:5,signal:6}[direction])+'-'+direction+'.html"]').setAttribute('aria-current','page');
select('.masthead').after(links);
const hero = document.createElement('section');
hero.className = 'hero-evidence';
hero.setAttribute('aria-label','Sample camera frame');
hero.innerHTML = '<img src="../assets/scene-before.jpg" alt="Prerecorded example of road traffic at a junction"><div class="hero-grid"></div><div class="hero-top"><span>VISION SENTINEL / CAMERA EVIDENCE</span><span>REPLAY · SAMPLE</span></div><div class="hero-bottom"><div><span class="eyebrow">SELECTED FRAME</span><strong>Before the movement change</strong><p>Replay station 01 · location unknown</p></div><span class="hero-time">−02.0<span>SECONDS</span></span></div><span class="target-mark"></span>';
if (direction === 'ember') {
  select('.title').after(hero);
  select('.title h1').innerHTML = 'Every detail.<br><span>In focus.</span>';
}
if (direction === 'paper') {
  const cover = document.createElement('div');
  cover.className = 'paper-ribbon';
  cover.innerHTML = '<span>VS / 014</span><span>INCIDENT RECORD<br>ILLUSTRATIVE CASE</span><span>07 NOV 2026</span>';
  select('.title').before(cover);
  select('.title h1').innerHTML = 'A clear record<br><em>of the event.</em>';
  select('.integrity h2').textContent = 'Supporting records';
}
if (direction === 'signal') {
  const grid = select('.layout');
  grid.prepend(hero);
  select('.title h1').innerHTML = 'Reconstruct<br><span>the moment.</span>';
  const ticks = document.createElement('div');
  ticks.className = 'signal-ticks';
  ticks.innerHTML = '<span>CAPTURE</span><i></i><span>ASSESS</span><i></i><span>REVIEW</span>';
  select('.title').after(ticks);
}
