"use strict";
const gpControl=document.createElement("div");
gpControl.innerHTML='<button class="secondary run-button" id="gp-predict" type="button">Predict forward with GP</button><p class="micro">Instant band-edge estimate from 84 development geometries.</p>';
$("run-form").after(gpControl);
const gpPanel=document.createElement("section");
gpPanel.className="panel";
gpPanel.hidden=true;
gpPanel.innerHTML='<div class="panel-head"><h2>GP forward prediction</h2><span class="badge">ML estimate</span></div><p id="gp-geometry"></p><div class="metrics" id="gp-metrics"></div><p id="gp-uncertainty" class="micro"></p><p id="gp-stale" class="notice amber" hidden>Inputs changed. Predict again to update these estimates.</p><p class="micro">GP predicts sampled-path edges. The band diagram below retains its displayed PWE source. GP uncertainty coverage has not been calibrated.</p><button type="button" class="secondary" id="gp-verify">Verify predicted geometry with PWE</button> <button type="button" class="text-button" id="gp-export">Export GP result</button><p id="gp-message" role="status"></p>';
document.querySelector(".visual-grid").before(gpPanel);
const gpValidation=document.createElement("div");
gpValidation.style.overflowX="auto";
gpValidation.innerHTML='<h3>Prediction validation</h3><table style="width:100%;border-collapse:collapse;text-align:left"><thead><tr><th>Quantity (GHz)</th><th>GP</th><th>PWE</th><th>Absolute error</th><th>Validation</th></tr></thead><tbody id="gp-validation-rows"></tbody></table><p class="micro" id="gp-validation-source"></p>';
$("gp-uncertainty").before(gpValidation);
text("gp-verify","Verify GP with M20 + M25");
function currentGPAssessment(){
  const v=gpComparisonResult()?.gp_verification;
  return v&&gpPrediction&&v.prediction.sides_um.every((x,i)=>Math.abs(x-gpPrediction.sides_um[i])<1e-8)&&v.prediction.edges_GHz.every((x,i)=>Math.abs(x-gpPrediction.edges_GHz[i])<1e-9)?v:null;
}
function gpComparisonResult(){
  const matches=r=>r?.spectrum?.sides_um?.every((v,i)=>Math.abs(v-gpPrediction.sides_um[i])<1e-8);
  if(gpPrediction?.saved_verification && matches(gpPrediction.saved_verification))return gpPrediction.saved_verification;
  return matches(state.result)?state.result:null;
}
function renderGPValidation(){
  if(!gpPrediction)return;
  const result=gpComparisonResult(), spectrum=result?.spectrum;
  const matched=spectrum?.sides_um?.every((v,i)=>Math.abs(v-gpPrediction.sides_um[i])<1e-8);
  const usable=matched&&[spectrum.lower_edge_GHz,spectrum.upper_edge_GHz].every(Number.isFinite);
  const verification=usable?currentGPAssessment():null;
  const predicted=[...gpPrediction.edges_GHz,gpPrediction.signed_gap_GHz,gpPrediction.midpoint_GHz];
  const actual=usable?[spectrum.lower_edge_GHz,spectrum.upper_edge_GHz,spectrum.upper_edge_GHz-spectrum.lower_edge_GHz,(spectrum.upper_edge_GHz+spectrum.lower_edge_GHz)/2]:[];
  $("gp-validation-rows").replaceChildren();
  ["Lower edge","Upper edge","Signed gap","Gap centre"].forEach((label,i)=>{
    const error=usable?Math.abs(predicted[i]-actual[i]):null;
    const a=verification?.assessment;
    const status=!usable?"Pending same-geometry PWE":i>1?"Derived comparison":a?(error<=a.tolerance_GHz&&a.edge_empirical_guards_GHz[i]<=a.tolerance_GHz?"Passed M25 + guard":"Failed M25 / guard"):spectrum.cutoff!==25?"M25 check pending":error<=0.05?"Within 0.05 GHz":"Outside 0.05 GHz";
    const row=document.createElement("tr");
    [label,fmt(predicted[i],5),usable?fmt(actual[i],5):"—",usable?fmt(error,5):"—",status].forEach(value=>{
      const cell=document.createElement("td");cell.textContent=value;cell.style.padding="10px 8px";cell.style.borderBottom="1px solid #dfe6e2";row.append(cell);
    });
    $("gp-validation-rows").append(row);
  });
  text("gp-validation-source",usable?`${result.origin==="saved"?"Saved":"Computed"} PWE M${spectrum.cutoff}, same L1/L2. Edge agreement uses 0.05 GHz per edge; it does not certify M20/M25 refinement or fabrication robustness. Source: ${result.source??result.id??"Studio result"}.`:"The displayed physics result belongs to another geometry. Run verification to populate this column. No comparison is accepted across different geometries.");
  if(verification){
    const a=verification.assessment;
    text("gp-validation-source",`Fresh M20 + M25 at unchanged geometry. Per-edge error + refinement guards: ${a.edge_empirical_guards_GHz.map(x=>fmt(x,5)).join(" / ")} GHz; tolerance ${fmt(a.tolerance_GHz,2)} GHz. ${verification.passed?"Both edges passed.":"Prediction did not pass all checks."} Sampled-path evidence; no continuum or fabrication certificate. Source: ${result.source}.`);
  }
}
const gpOriginalApplyResult=applyResult;
applyResult=function(result){
  gpOriginalApplyResult(result);
  if(result.gp_verification){
    showGPPrediction(result.gp_verification.prediction);
    text("quality-label","GP M25 edge error");
    text("quality-value",fmt(Math.max(...result.gp_verification.assessment.edge_errors_M25_GHz),5));
    text("quality-note","GHz · both edges + refinement checked");
    text("validation-title",result.gp_verification.passed?"GP verification passed · M25 + empirical guard":"GP verification failed · inspect edge errors and guards");
    text("validation-copy",`Unchanged geometry at M20 and M25. Per-edge error at M20 + refinement change must be ≤ ${result.gp_verification.assessment.tolerance_GHz} GHz. This is a forward prediction check, not an inverse search.`);
    document.querySelector(".check-icon").textContent=result.gp_verification.passed?"✓":"!";
  }
  renderGPValidation();
};
let gpPrediction=null;
let gpRequest=0;
const gpOriginalRenderJob=renderJob;
renderJob=function(job){
  gpOriginalRenderJob(job);
  const running=!["complete","failed","cancelled","timed_out"].includes(job.status);
  $("gp-verify").disabled=running;
  $("gp-predict").disabled=running;
  if(job.request.verify_gp){
    if(!gpPrediction)showGPPrediction(job.request.gp_prediction);
    text("gp-message",running?`Fresh verification running: ${job.phase}. Displayed comparisons remain previous evidence until this run completes.`:job.result?`Fresh GP verification ${job.result.gp_verification.passed?"passed":"failed"}. See errors and refinement guards above.`:`Verification ${job.status}: ${job.error||job.phase}`);
  }
};
function updateGPVisibility(){
  gpControl.hidden=state.mode!=="forward";
  if(gpPrediction)$("gp-stale").hidden=getSides().every((v,i)=>Math.abs(v-gpPrediction.sides_um[i])<1e-8);
}
document.addEventListener("input",updateGPVisibility);
document.addEventListener("click",()=>setTimeout(updateGPVisibility,0));
$("gp-predict").onclick=async()=>{
  if(!state.data||!validSides()){message("Enter dimensions inside the displayed bounds.");return;}
  const request=++gpRequest;
  $("gp-predict").disabled=true;
  try{
    const sides=getSides();
    const response=await fetch("/api/gp?"+new URLSearchParams({l1:sides[0],l2:sides[1]}));
    const data=await response.json();
    if(!response.ok)throw Error(data.error);
    if(request!==gpRequest)return;
    showGPPrediction(data);
  }catch(error){message(error.message);}
  finally{$("gp-predict").disabled=false;}
};
function showGPPrediction(data){
    gpPrediction=data;gpPanel.hidden=false;
    text("gp-geometry",`L1 ${fmt(data.sides_um[0],5)} µm · L2 ${fmt(data.sides_um[1],5)} µm · ${fmt(data.prediction_seconds*1000,2)} ms model evaluation`);
    $("gp-metrics").replaceChildren();
    [["Lower edge",data.edges_GHz[0]],["Upper edge",data.edges_GHz[1]],
      ["Signed gap",data.signed_gap_GHz],["Gap centre",data.midpoint_GHz]].forEach(([label,value])=>{
      const item=document.createElement("div");item.className="metric";
      const title=document.createElement("span");title.textContent=label;
      const number=document.createElement("strong");number.textContent=fmt(value,5);
      const units=document.createElement("small");units.textContent="GHz · GP prediction";
      item.append(title,number,units);$("gp-metrics").append(item);
    });
    text("gp-uncertainty",`GP standard deviations: lower ${fmt(data.standard_deviation_GHz[0],6)} GHz; upper ${fmt(data.standard_deviation_GHz[1],6)} GHz.`);
    text("gp-message","Verify GP runs fresh M20 and M25 at this exact geometry. Progress and cancellation appear in the job panel.");
    renderGPValidation();
    updateGPVisibility();
}
$("gp-export").onclick=()=>download("gp-forward-result.json",JSON.stringify({prediction:gpPrediction,verification:currentGPAssessment(),source:currentGPAssessment()?gpComparisonResult().source:null},null,2),"application/json");
$("gp-verify").onclick=async()=>{
  if(state.job){text("gp-message","A Studio physics job is already running.");return;}
  setMode("forward");setSides(gpPrediction.sides_um);
  if(!$("acknowledge").checked){text("gp-message","Check the sampled-path acknowledgement, then select verification again.");$("acknowledge").focus();return;}
  setBusy(true);$("gp-verify").disabled=true;message("");
  try{
    const job=await api("/api/jobs",{mode:"forward",verify_gp:true,sides_um:gpPrediction.sides_um,
      device:$("device").value,runtime_minutes:Number($("budget").value),acknowledge:true});
    state.job=job.id;showGPPrediction(job.request.gp_prediction);renderJob(job);pollJob();
  }catch(error){setBusy(false);text("gp-message",error.message);}
  finally{$("gp-verify").disabled=Boolean(state.job);}
};
