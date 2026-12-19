const inversePanel = document.createElement('section');
inversePanel.className = 'panel inverse-workspace';
inversePanel.innerHTML = '<h2>Design from a frequency window</h2><p>Enter f1 and f2 in inverse mode, then generate a GP design.</p><button type="button" class="secondary" id="inverse-propose">Generate GP design</button><p id="inverse-answer" role="status"></p><button type="button" class="secondary" id="inverse-verify" disabled>Verify target with M20 + M25</button>';
document.querySelector('.visual-grid').before(inversePanel);
let inverseProposal = null;
function invalidateInverse() {
  inverseProposal = null;
  $('inverse-verify').disabled = true;
}
['target', 'target-upper', 'l1', 'l2'].forEach(id => $(id).addEventListener('input', invalidateInverse));
$('inverse-propose').onclick = async () => {
  if (state.job) { message('Wait for the current calculation to finish.'); return; }
  setMode('inverse');
  invalidateInverse();
  $('inverse-propose').disabled = true;
  try {
    const target = [Number($('target').value), Number($('target-upper').value)];
    const response = await fetch('/api/inverse?' + new URLSearchParams({f1:target[0], f2:target[1]}));
    const result = await response.json();
    if (!response.ok) throw Error(result.error || 'Proposal failed');
    if (target.some((v,i) => v !== Number($(i ? 'target-upper' : 'target').value))) return;
    inverseProposal = result;
    setSides(result.proposal.sides_um);
    $('start-method').value = 'manual';
    text('inverse-answer', `L1 ${fmt(result.proposal.sides_um[0],6)} µm · L2 ${fmt(result.proposal.sides_um[1],6)} µm. GP edges ${result.proposal.predicted_edges_GHz.map(v=>fmt(v,5)).join(' – ')} GHz. Awaiting PWE verification.`);
    $('inverse-verify').disabled = false;
  } catch (error) { text('inverse-answer', error.message); }
  finally { $('inverse-propose').disabled = false; }
};
$('inverse-verify').onclick = () => {
  if (!inverseProposal || state.job) return;
  setMode('inverse');
  setSides(inverseProposal.proposal.sides_um);
  $('target').value = String(inverseProposal.target_edges_GHz[0]);
  $('target-upper').value = String(inverseProposal.target_edges_GHz[1]);
  $('start-method').value = 'manual';
  $('run-form').requestSubmit();
};
