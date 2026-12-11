const filter = document.getElementById('filter');
if (filter) filter.addEventListener('input', () => {
  const term = filter.value.toLocaleLowerCase().trim();
  const cards = [...document.querySelectorAll('.table-section, .plot')];
  for (const card of cards) card.hidden = !card.textContent.toLocaleLowerCase().includes(term);
  document.getElementById('matches').textContent = term ? cards.filter(x => !x.hidden).length + ' matching items' : '';
});
document.querySelectorAll('a[href^="#"]').forEach(link => link.addEventListener('click', () => {
  const target = document.getElementById(link.hash.slice(1));
  if (target) {target.hidden = false; const detail = target.querySelector('details'); if(detail) detail.open = true;}
}));
const printButton = document.getElementById('print');
if (printButton) printButton.addEventListener('click', () => window.print());
let states = [];
window.addEventListener('beforeprint', () => {
  states = [...document.querySelectorAll('details')].map(el => [el, el.open]);
  for (const [el] of states) el.open = true;
});
window.addEventListener('afterprint', () => {for (const [el, open] of states) el.open = open;});
