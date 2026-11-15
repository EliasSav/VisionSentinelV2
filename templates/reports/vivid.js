const vividTitles = {
  voltage: 'See the event.<br><span>Own the detail.</span>',
  flare: 'Clear evidence.<br><em>Bold decisions.</em>',
  pulse: 'Trace the signal.<br><span>See the story.</span>'
};
const vividDirection = document.body.dataset.vivid;
document.querySelector('.title h1').innerHTML = vividTitles[vividDirection];
document.querySelector('.title .eyebrow').textContent = vividDirection.toUpperCase()+' / VISION SENTINEL';
document.querySelector('.preview > span').textContent = 'VIBRANT SERIES · SAMPLE DATA';
document.querySelector('.preview > a').href = 'vivid-collection.html';
document.querySelector('.preview > a').textContent = '← Vibrant collection';
document.querySelector('.brand').href = 'vivid-collection.html';
document.querySelector('.orange-switcher').innerHTML = '<span>VIBRANT SERIES / 07—09</span><a href="07-voltage.html">Voltage</a><a href="08-flare.html">Flare</a><a href="09-pulse.html">Pulse</a>';
const selectedLink = [...document.querySelectorAll('.orange-switcher a')].find(link => link.textContent.toLowerCase() === vividDirection);
selectedLink.setAttribute('aria-current','page');
