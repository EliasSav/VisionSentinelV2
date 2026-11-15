const safetyTheme = document.body.dataset.safety;
const sourceEmblem = document.querySelector('.emblem');
sourceEmblem.src = 'safety-emblem.svg';
document.querySelector('.brand').href = 'safety-collection.html';
document.querySelector('.preview > a').href = 'safety-collection.html';
document.querySelector('.preview > a').textContent = '← Report collection';
document.querySelector('.preview > span').textContent = 'SAFETY REPORT STUDY · SAMPLE DATA';
document.querySelector('.title h1').textContent = 'Incident assessment report';
document.querySelector('.title .eyebrow').textContent = 'VISION SENTINEL / TRAFFIC MONITORING';
const edition = document.createElement('div');
edition.className = 'report-edition';
edition.innerHTML = '<span>DESIGN '+(safetyTheme === 'white' ? '11 / FORMAL' : '10 / OPERATIONS')+'</span><span>ILLUSTRATIVE CASE · PRERECORDED EVIDENCE</span>';
document.querySelector('.masthead').after(edition);
const notice = document.createElement('aside');
notice.className = 'review-notice';
notice.setAttribute('aria-label','Review status');
notice.innerHTML = '<span class="notice-icon">!</span><div><strong>Operator assessment requested</strong><p>Review the sequence and available evidence before recording a decision.</p></div>';
document.querySelector('.title').after(notice);
function updateReviewNotice() {
  const status = document.getElementById('status').value;
  const title = notice.querySelector('strong');
  const message = notice.querySelector('p');
  if (status === 'rejected') {
    title.textContent = 'AI assessment rejected the suspected incident';
    message.textContent = 'The case and original evidence remain available for operator review.';
  } else if (status === 'verified') {
    title.textContent = 'AI assessment available for operator review';
    message.textContent = 'Compare the model assessment with the original footage and recorded signals.';
  } else if (status === 'inferred') {
    title.textContent = 'Visual evidence is incomplete';
    message.textContent = 'The estimated impact occurred during an obstructed period. Review the observations before and after it.';
  } else {
    title.textContent = 'Operator assessment requested';
    message.textContent = 'Review the sequence and available evidence before recording a decision.';
  }
}
document.getElementById('status').addEventListener('change',updateReviewNotice);
