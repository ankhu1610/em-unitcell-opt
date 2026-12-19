const el = id => document.getElementById(id);
let prediction;
fetch('/api/gp').then(r=>r.json()).then(m=>{
  el('model').textContent = `GP trained on ${m.training_geometries} development geometries. ${m.validation}.`;
  ['l1','l2'].forEach((id,i)=>{el(id).min=m.bounds_um[i][0];el(id).max=m.bounds_um[i][1];});
  el('bounds').textContent=m.bounds_um.map((b,i)=>`L${i+1}: ${b[0].toFixed(5)}–${b[1].toFixed(5)} µm`).join(' · ');
}).catch(e=>{el('error').textContent=e.message;});
el('form').onsubmit=async event=>{
  event.preventDefault();el('error').textContent='';el('result').hidden=true;
  try{
    const response=await fetch('/api/gp?'+new URLSearchParams({l1:el('l1').value,l2:el('l2').value}));
    const data=await response.json();if(!response.ok)throw Error(data.error);
    prediction=data;el('values').replaceChildren();
    const rows=[['Lower edge',data.edges_GHz[0]],['Upper edge',data.edges_GHz[1]],
      ['Signed gap',data.signed_gap_GHz],['Midpoint',data.midpoint_GHz],
      ['Lower-edge standard deviation',data.standard_deviation_GHz[0]],
      ['Upper-edge standard deviation',data.standard_deviation_GHz[1]]];
    rows.forEach(([name,value])=>{const tr=document.createElement('tr');[name,value.toFixed(6)].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td);});el('values').append(tr);});
    el('timing').textContent=`Model evaluation: ${(data.prediction_seconds*1000).toFixed(2)} ms. Physics verification pending.`;
    el('job').textContent='';el('result').hidden=false;
  }catch(e){el('error').textContent=e.message;}
};
el('verify').onclick=async()=>{
  if(!prediction)return;
  el('verify').disabled=true;
  try{
    const bootstrap=await fetch('/api/bootstrap').then(r=>r.json());
    const response=await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':bootstrap.csrf_token},
      body:JSON.stringify({mode:'forward',sides_um:prediction.sides_um,device:'cuda',runtime_minutes:30,acknowledge:true})});
    const data=await response.json();if(!response.ok)throw Error(data.error);
    el('job').textContent='PWE verification submitted. Open PWE Studio to follow the job.';
  }catch(e){el('job').textContent=e.message;}
  finally{el('verify').disabled=false;}
};
