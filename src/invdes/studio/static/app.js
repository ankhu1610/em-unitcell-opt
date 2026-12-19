"use strict";

const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const state = {data: null, mode: "forward", solver: "gp", result: null, job: null, poll: null, stale: false, hoverIndex: 0};
const fmt = (value, digits = 3) => Number(value).toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const text = (id, value) => { $(id).textContent = value; };
function svgNode(tag, attributes = {}, content) {
  const node = document.createElementNS(NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (content !== undefined) node.textContent = content;
  return node;
}
function svgText(parent, x, y, content, attributes = {}) {
  const node = svgNode("text", {x, y, fill: "#64767c", "font-family": "Segoe UI, Arial, sans-serif", "font-size": 11, ...attributes}, content);
  parent.append(node); return node;
}
function message(value) { text("global-message", value); $("global-message").hidden = !value; }
function getSides() { return [Number($("l1").value), Number($("l2").value)]; }
function validSides() {
  return ["l1", "l2"].every((id, i) => $(id).value !== "" && $(id).checkValidity() && Number($(id).value) >= state.data.bounds_um[i][0] && Number($(id).value) <= state.data.bounds_um[i][1]);
}
function setSides(sides) {
  ["l1", "l2"].forEach((id, i) => { $(id).value = String(sides[i]); $(id+"-range").value = String(sides[i]); });
  geometryChanged();
}
function geometryChanged() {
  const valid = validSides();
  if (valid) drawCell(getSides());
  state.stale = !valid || !state.result || getSides().some((v, i) => Math.abs(v-state.result.spectrum.sides_um[i]) > 1e-8);
  $("stale").hidden = !state.stale;
  if (state.data) drawAtlas();
  updateExampleSelection();
}
function updateRunLabels() {
  const isGp = state.solver === "gp";
  if (state.mode === "forward") {
    text("mode-title", "Define your unit cell");
    text("mode-copy", isGp ? "Choose the two parent-triangle side lengths. Frozen GP predicts band edges instantly." : "Choose the two parent-triangle side lengths. Optional PWE computes full bands.");
    text("run-label", isGp ? "Run GP forward" : "Run PWE forward");
  } else {
    text("mode-title", "Find a target response");
    text("mode-copy", isGp ? "Set lower and upper gap edges in GHz. GP finds matching L1/L2 without running PWE." : "Set lower and upper gap edges in GHz. Optional PWE verifies both edges.");
    text("run-label", isGp ? "Find GP inverse" : "Find PWE inverse");
  }
}
function setSolver(solver) {
  state.solver = solver === "pwe" ? "pwe" : "gp";
  if ($("solver")) $("solver").value = state.solver;
  const isPwe = state.solver === "pwe";
  $("pwe-options").hidden = !isPwe;
  text("solver-badge", isPwe ? "optional PWE" : "default: GP");
  text("solver-hint", isPwe ? "Optional PWE solver enabled. Runs full 281-k plane-wave bands cleanly." : "Uses the frozen 184-point GP surrogate for instant predictions without running PWE.");
  text("run-note", isPwe ? "Optional PWE calculations can take several minutes. Saved examples load instantly." : "Instant GP surrogate prediction (no PWE solve). Switch Model solver to PWE if needed.");
  updateRunLabels();
}
function setMode(mode) {
  state.mode = mode;
  for (const item of ["forward", "inverse"]) {
    $("mode-"+item).classList.toggle("active", item === mode);
    $("mode-"+item).setAttribute("aria-pressed", String(item === mode));
  }
  $("inverse-fields").hidden = mode !== "inverse";
  $("target").required = mode === "inverse";
  $("target").disabled = mode !== "inverse";
  $("target-upper").disabled = mode !== "inverse"; $("target-upper").required = mode === "inverse";
  updateRunLabels();
}

function drawCell(sides) {
  const svg = $("unit-cell"); svg.replaceChildren();
  svg.append(svgNode("title", {}, `Para primitive cell. L1 ${fmt(sides[0])} micrometres, L2 ${fmt(sides[1])} micrometres. Air holes in dielectric epsilon 9.`));
  svg.append(svgNode("rect", {width: 440, height: 350, fill: "#ffffff"}));
  const a = state.data.config.a_um, height = Math.sqrt(3)*a/2, scale = .99;
  const xy = (x, y) => [35+scale*x, 275-scale*y];
  const points = [[0,0],[a,0],[1.5*a,height],[.5*a,height]].map(p=>xy(...p));
  const boundary = points.map(p=>p.join(",")).join(" ");
  const defs = svgNode("defs");
  const pattern = svgNode("pattern", {id: "cell-dots", width: 14, height: 14, patternUnits: "userSpaceOnUse"});
  pattern.append(svgNode("circle", {cx: 2, cy: 2, r: .6, fill: "#e5ebe4"})); defs.append(pattern);
  const cellClip = svgNode("clipPath", {id:"cell-boundary"}); cellClip.append(svgNode("polygon", {points: boundary})); defs.append(cellClip);
  svg.append(defs, svgNode("rect", {x: 15, y: 20, width: 410, height: 280, fill: "url(#cell-dots)"}));
  svg.append(svgNode("polygon", {points: boundary, fill: "#204b51", stroke: "#153d43", "stroke-width": 1.5}));
  const holes = svgNode("g", {"clip-path":"url(#cell-boundary)"});
  const centers = [[a,a/Math.sqrt(3)],[a/2,a/(2*Math.sqrt(3))]];
  let serial = 0;
  sides.forEach((side, i) => {
    const h = side/(2*Math.sqrt(3)), orientation = i === 0 ? -1 : 1;
    for (let m=-1;m<=1;m++) for (let n=-1;n<=1;n++) {
      const cx=centers[i][0]+m*a+n*a/2, cy=centers[i][1]+n*height;
      const vertices=[[cx,cy+orientation*2*h],[cx-side/2,cy-orientation*h],[cx+side/2,cy-orientation*h]].map(p=>xy(...p));
      const clip = svgNode("clipPath", {id:"hole-"+serial});
      clip.append(svgNode("polygon", {points:vertices.map(p=>p.join(",")).join(" ")})); defs.append(clip);
      const [x,y]=xy(cx,cy);
      holes.append(svgNode("circle", {cx:x, cy:y, r:scale*side/(1.5*Math.sqrt(3)), fill:"#d9f0df", "clip-path":"url(#hole-"+serial+")"}));
      serial++;
    }
  });
  svg.append(holes);
  svg.append(svgNode("polygon", {points:boundary, fill:"none", stroke:"#699b96", "stroke-width":1.3, "stroke-dasharray":"5 4"}));
  centers.forEach((center,i) => { const [x,y]=xy(...center); svgText(svg,x,y+4,"L"+(i+1),{"font-size":15,"font-weight":650,"text-anchor":"middle",fill:"#276354"}); });
  const [left] = xy(0,0), [right] = xy(a,0);
  svg.append(svgNode("path", {d:`M${left} 290v16 M${right} 290v16 M${left} 299H${right} M${left+5} 296l-5 3 5 3 M${right-5} 296l5 3-5 3`,stroke:"#809a95",fill:"none","stroke-width":1}));
  svgText(svg,(left+right)/2,320,`a = ${fmt(a,1)} μm`,{"text-anchor":"middle","font-size":11});
  svgText(svg,25,33,"a₁ = (a, 0)   ·   a₂ = (a/2, √3a/2)",{"font-size":10,fill:"#79918b"});
  svgText(svg,390,325,"x →",{"font-size":10}); svgText(svg,390,310,"y ↑",{"font-size":10});
  text("cell-l1",`L1 = ${fmt(sides[0])} μm`); text("cell-l2",`L2 = ${fmt(sides[1])} μm`);
}

function drawBands() {
  const result=state.result.spectrum, svg=$("band-chart"); svg.replaceChildren();
  svg.setAttribute("tabindex","0");
  svg.append(svgNode("rect",{width:660,height:350,fill:"#ffffff"}));
  if (!Array.isArray(result.frequencies_GHz)) {
    state.chart=null;
    const f1=result.lower_edge_GHz, f2=result.upper_edge_GHz, sig=result.std_GHz||[0,0];
    const plot={x:70,y:28,w:550,h:250};
    const fmin=Math.floor((Math.min(f1,f2)-12)/10)*10, fmax=Math.ceil((Math.max(f1,f2)+12)/10)*10;
    const Y=v=>plot.y+plot.h-(v-fmin)/Math.max(fmax-fmin,1e-6)*plot.h;
    for(let value=fmin;value<=fmax;value+=10){const y=Y(value);svg.append(svgNode("line",{x1:plot.x,y1:y,x2:plot.x+plot.w,y2:y,stroke:"#e6ece6","stroke-width":1}));svgText(svg,plot.x-10,y+4,String(value),{"text-anchor":"end","font-size":11});}
    if(result.positive_gap)svg.append(svgNode("rect",{x:plot.x,y:Y(f2),width:plot.w,height:Y(f1)-Y(f2),fill:"#e7f1df"}));
    if(sig[0]>0){const top1=Y(f1+sig[0]),bot1=Y(f1-sig[0]);svg.append(svgNode("rect",{x:plot.x,y:top1,width:plot.w,height:Math.max(2,bot1-top1),fill:"#386ed1","fill-opacity":0.14}));}
    if(sig[1]>0){const top2=Y(f2+sig[1]),bot2=Y(f2-sig[1]);svg.append(svgNode("rect",{x:plot.x,y:top2,width:plot.w,height:Math.max(2,bot2-top2),fill:"#d78242","fill-opacity":0.14}));}
    svg.append(svgNode("line",{x1:plot.x,y1:Y(f1),x2:plot.x+plot.w,y2:Y(f1),stroke:"#386ed1","stroke-width":2.6}));
    svg.append(svgNode("line",{x1:plot.x,y1:Y(f2),x2:plot.x+plot.w,y2:Y(f2),stroke:"#d78242","stroke-width":2.6}));
    svgText(svg,plot.x+10,Y(f1)-6,`f₁ max (GP): ${fmt(f1,3)} ± ${fmt(sig[0],3)} GHz`,{"font-size":11,"font-weight":600,fill:"#2b56a8"});
    svgText(svg,plot.x+10,Y(f2)-6,`f₂ min (GP): ${fmt(f2,3)} ± ${fmt(sig[1],3)} GHz`,{"font-size":11,"font-weight":600,fill:"#a9591d"});
    if(result.positive_gap)svgText(svg,plot.x+plot.w-10,Y((f1+f2)/2)+4,`GP gap: ${fmt(result.gap_GHz,3)} GHz`,{"text-anchor":"end","font-size":12,"font-weight":650,fill:"#366230"});
    svgText(svg,18,plot.y+plot.h/2,"Frequency (GHz)",{transform:`rotate(-90 18 ${plot.y+plot.h/2})`,"text-anchor":"middle","font-size":11});
    svgText(svg,plot.x+plot.w/2,324,"GP surrogate predicts extrema edges only (no PWE k-path run)",{"text-anchor":"middle","font-size":10});
    text("band-tooltip","GP prediction shown. Switch Model solver to PWE if you want full k-path bands.");
    return;
  }
  svg.setAttribute("aria-label",`Band diagram for L1 ${fmt(result.sides_um[0])}, L2 ${fmt(result.sides_um[1])} micrometres, M${result.cutoff}. Gap ${fmt(result.gap_GHz)} GHz. Use left and right arrows to inspect samples.`);
  svg.append(svgNode("title",{},`PWE M${result.cutoff} · L1=${fmt(result.sides_um[0])} μm · L2=${fmt(result.sides_um[1])} μm`));
  const k=result.path_parameters, f=result.frequencies_GHz;
  const plot={x:63,y:22,w:566,h:263};
  const top=Math.ceil(Math.max(...f.flat())/25)*25;
  const X=v=>plot.x+(v-.1)/2.8*plot.w, Y=v=>plot.y+plot.h-v/top*plot.h;
  if (result.positive_gap) svg.append(svgNode("rect",{x:plot.x,y:Y(result.upper_edge_GHz),width:plot.w,height:Y(result.lower_edge_GHz)-Y(result.upper_edge_GHz),fill:"#e7f1df"}));
  const step=top<=200?25:50;
  for(let value=0;value<=top;value+=step){const y=Y(value);svg.append(svgNode("line",{x1:plot.x,y1:y,x2:plot.x+plot.w,y2:y,stroke:"#e6ece6","stroke-width":1}));svgText(svg,plot.x-12,y+4,String(value),{"text-anchor":"end","font-size":11});}
  for(const [v,label] of [[.1,"0.10"],[1,"M · 1"],[2,"K · 2"],[2.9,"2.90"]]){
    svg.append(svgNode("line",{x1:X(v),y1:plot.y,x2:X(v),y2:plot.y+plot.h,stroke:"#d9e1d9","stroke-dasharray":"4 4","stroke-width":1}));
    svgText(svg,X(v),plot.y+plot.h+24,label,{"text-anchor":"middle","font-size":11,fill:"#3a5257"});
  }
  ["#386ed1","#d78242"].forEach((color,band)=>{
    const d=f.map((row,i)=>`${i?"L":"M"}${X(k[i]).toFixed(3)},${Y(row[band]).toFixed(3)}`).join(" ");
    svg.append(svgNode("path",{d,fill:"none",stroke:color,"stroke-width":2.6,"stroke-linejoin":"round","stroke-linecap":"round"}));
    const idx=band===0?f.reduce((a,row,i)=>row[0]>f[a][0]?i:a,0):f.reduce((a,row,i)=>row[1]<f[a][1]?i:a,0);
    svg.append(svgNode("circle",{cx:X(k[idx]),cy:Y(f[idx][band]),r:4,fill:"white",stroke:color,"stroke-width":2}));
  });
  svgText(svg,18,plot.y+plot.h/2,"Frequency (GHz)",{transform:`rotate(-90 18 ${plot.y+plot.h/2})`,"text-anchor":"middle","font-size":11});
  svgText(svg,plot.x+plot.w/2,334,"Normalized path coordinate t · Γ endpoints excluded",{"text-anchor":"middle","font-size":10});
  if(result.positive_gap && Y(result.lower_edge_GHz)-Y(result.upper_edge_GHz)>12){svgText(svg,plot.x+plot.w-10,Y((result.lower_edge_GHz+result.upper_edge_GHz)/2)+3,`${fmt(result.gap_GHz,2)} GHz`,{"text-anchor":"end","font-size":10,fill:"#4a7343","font-weight":600});}
  svg.append(svgNode("line",{id:"hover-line",x1:X(k[0]),y1:plot.y,x2:X(k[0]),y2:plot.y+plot.h,stroke:"#729289","stroke-width":1,visibility:"hidden"}));
  state.chart={plot,X,Y,k,f};
  text("band-tooltip","Hover or use ← → on the plot to inspect k and both frequencies.");
}
function inspectBand(index) {
  if(!state.chart)return;
  const {k,f,X}=state.chart; index=Math.max(0,Math.min(k.length-1,index));state.hoverIndex=index;
  const line=$("hover-line");line.setAttribute("x1",X(k[index]));line.setAttribute("x2",X(k[index]));line.setAttribute("visibility","visible");
  text("band-tooltip",`t = ${fmt(k[index],2)}   ·   f₁ = ${fmt(f[index][0])} GHz   ·   f₂ = ${fmt(f[index][1])} GHz`);
}

function applyResult(result) {
  state.result=result; setSides(result.spectrum.sides_um);
  const r=result.spectrum, a=result.assessment, isGp=result.solver==="gp"||Boolean(r.is_surrogate);
  text("gap-value",fmt(r.gap_GHz));text("mid-value",fmt(r.midgap_GHz));text("relative-value",fmt(r.relative_gap_percent,2)+"%");
  text("gap-note",r.positive_gap?"GHz · band 1 → 2":"GHz · bands overlap");
  if(isGp){
    const maxSig=r.checks?.gp_max_std_GHz??Math.max(...(r.std_GHz||[0]));
    text("quality-label",a?(result.target_edges_GHz?"GP max edge error":"GP gap error"):"GP ±1σ uncertainty");
    text("quality-value",a?fmt(a.error_GP_GHz,4):fmt(maxSig,3));
    text("quality-note",a?`GHz · tol ±${fmt(a.existing_tolerance_GHz,2)} · GP std ${fmt(maxSig,3)}`:`GHz · ${r.checks?.training_points||184} PWE points (no PWE run)`);
    text("provenance","GP Surrogate · Fast");
    text("result-heading",`GP prediction · L1 ${fmt(r.sides_um[0])} μm / L2 ${fmt(r.sides_um[1])} μm`);
    text("validation-title",a?(result.success?"GP inverse matched target edges":"GP inverse finished (inspect residual)"):"GP forward prediction complete (no PWE solved)");
    const fem=r.fem_estimated_edges_GHz?` FEM offset estimate: ${r.fem_estimated_edges_GHz.map(x=>fmt(x,2)).join(" – ")} GHz.`:""
    text("validation-copy",(a?`Predicted edges ${(a.edges_GP_GHz||[r.lower_edge_GHz,r.upper_edge_GHz]).map(x=>fmt(x,3)).join(" to ")} GHz (±1σ ${(r.std_GHz||[0,0]).map(x=>fmt(x,3)).join(", ")} GHz).${fem}`:`±1σ uncertainty: ${(r.std_GHz||[0,0]).map(x=>fmt(x,3)).join(", ")} GHz.${fem}`)+" Switch Model solver to PWE to run full bands.");
    document.querySelector(".check-icon").textContent=a&&result.success?"✓":"i";
    text("provenance-detail",`Source: ${result.source}. Evaluation: ${r.evaluation_key}. Model SHA-256: ${r.checks?.model_sha256||"—"}. Max GP std: ${fmt(maxSig,4)} GHz.`);
  }else{
    text("quality-label",a?(result.target_edges_GHz?"Maximum M25 edge error":`M25 error vs ${fmt(result.target_gap_GHz,1)} GHz`):"Numerical check");
    text("quality-value",a?fmt(a.error_M25_GHz,4):"M20");
    text("quality-note",a?`GHz · tolerance ±${fmt(a.existing_tolerance_GHz,2)}`:"No M25 refinement for this run");
    text("provenance",`${result.origin==="saved"?"Saved evidence":"Fresh calculation"} · M${r.cutoff}`);
    text("result-heading",`${result.origin==="saved"?"Saved":"Computed"} geometry · L1 ${fmt(r.sides_um[0])} μm / L2 ${fmt(r.sides_um[1])} μm`);
    text("validation-title",a?(result.success?"M25 target match · empirical guard passed":"Inverse unresolved · inspect the check below"):"Forward spectrum complete · M20 only");
    text("validation-copy",a?`M20 → M25 change (max over edges for two-edge requests): ${fmt(a.cutoff_gap_change_GHz,5)} GHz. Error + refinement: ${fmt(a.error_plus_refinement_GHz,5)} / ${fmt(a.existing_tolerance_GHz,2)} GHz. Same geometry at both cutoffs.`:"Residual and CPU/device checks are retained in the JSON. A completed M20 spectrum is not an independent M25 or continuum certificate.");
    document.querySelector(".check-icon").textContent=a&&result.success?"✓":a?"!":"i";
    text("provenance-detail",`Source: ${result.source}. Evaluation: ${r.evaluation_key}. Scientific fingerprint: ${r.scientific_fingerprint}. Gradient reliability: ${r.gradient_reliable?"reliable under numerical checks":"unreliable; polling used where needed"}. Maximum relative eigenpair residual: ${Number(r.checks.max_relative_eigenpair_residual).toExponential(3)}.`);
    if(result.target_edges_GHz){
      const v=result.vpc_pair;
      text("validation-copy",`Requested edges ${result.target_edges_GHz.map(x=>fmt(x,4)).join(" to ")} GHz. M25 edge errors: ${a.edge_errors_M25_GHz.map(x=>fmt(x,5)).join(", ")} GHz. Per-edge empirical guards: ${a.edge_empirical_guards_GHz.map(x=>fmt(x,5)).join(", ")} GHz. VPC1 L1/L2: ${v.VPC1_sides_um.map(x=>fmt(x,4)).join(" / ")} μm; VPC2: ${v.VPC2_sides_um.map(x=>fmt(x,4)).join(" / ")} μm. Berry analysis pending; topological protection not established.`);
    }
  }
  text("lower-edge",fmt(r.lower_edge_GHz)+" GHz");text("upper-edge",fmt(r.upper_edge_GHz)+" GHz");
  drawBands();renderTrace(result.search);updateExampleSelection();
}
function renderTrace(search) {
  const holder=$("trace");holder.replaceChildren();if(!search)return;
  const title=document.createElement("p");title.textContent=`Search trace · ${search.status} · ${search.trial_evaluations} trial evaluations`;holder.append(title);
  const table=document.createElement("table"),thead=document.createElement("thead"),tr=document.createElement("tr");
  for(const label of ["Step","Method","Gap (GHz)","Residual (GHz)","Decision"]){const th=document.createElement("th");th.textContent=label;tr.append(th);}thead.append(tr);table.append(thead);
  const tbody=document.createElement("tbody");
  for(const [i,row] of search.trace.entries()){
    const line=document.createElement("tr");
    for(const value of [i,row.method||row.event,Number.isFinite(row.gap_GHz)?fmt(row.gap_GHz,6):"—",Number.isFinite(row.residual_GHz)?fmt(row.residual_GHz,6):"—",row.accepted===undefined?"Initial / control":row.accepted?"Accepted":"Rejected"]){const td=document.createElement("td");td.textContent=value;line.append(td);}tbody.append(line);
  }table.append(tbody);holder.append(table);
}
function buildExamples() {
  const holder=$("examples");holder.replaceChildren();
  state.data.catalog.forEach(result=>{
    const button=document.createElement("button");button.type="button";button.className="example";button.dataset.id=result.id;
    const top=document.createElement("div");top.className="example-top";
    const strong=document.createElement("strong");strong.textContent=fmt(result.target_gap_GHz,1)+" ";const small=document.createElement("small");small.textContent="GHz";strong.append(small);
    const badge=document.createElement("span");badge.className="example-status";badge.textContent=result.success?"M25 checked":"Unresolved";top.append(strong,badge);
    const caption=document.createElement("p");caption.textContent=`L1 ${fmt(result.spectrum.sides_um[0],2)} · L2 ${fmt(result.spectrum.sides_um[1],2)} μm`;
    const arrow=document.createElement("span");arrow.className="arrow";arrow.textContent="↗";arrow.setAttribute("aria-hidden","true");
    button.append(top,caption,arrow);button.setAttribute("aria-label",`Load saved ${result.target_gap_GHz} GHz target example`);
    button.addEventListener("click",()=>{if(state.job)return;message("");$("target").value=String(result.spectrum.lower_edge_GHz);$("target-upper").value=String(result.spectrum.upper_edge_GHz);applyResult(result);});holder.append(button);
  });
}
function updateExampleSelection() {
  document.querySelectorAll(".example").forEach(button=>{
    const selected=state.result?.id===button.dataset.id&&!state.stale;
    button.classList.toggle("selected",selected);button.setAttribute("aria-pressed",String(selected));
  });
}

function heatColor(value,min,max) {
  const stops=[[237,244,226],[139,203,166],[49,144,128],[24,72,84]];
  const t=Math.min(2.999999,Math.max(0,(value-min)/(max-min||1)*3)),i=Math.floor(t),f=t-i;
  return `rgb(${stops[i].map((v,j)=>Math.round(v+(stops[i+1][j]-v)*f)).join(",")})`;
}
function drawAtlas() {
  if(!state.data)return;
  const canvas=$("atlas"),ctx=canvas.getContext("2d"),atlas=state.data.atlas,n=atlas.size,v=atlas.gaps_GHz;
  const area={x:68,y:22,w:520,h:285},min=Math.min(...v),max=Math.max(...v),b=state.data.bounds_um;
  const X=x=>area.x+x*area.w,Y=y=>area.y+(1-y)*area.h;
  ctx.clearRect(0,0,660,385);ctx.fillStyle="#fff";ctx.fillRect(0,0,660,385);
  for(let i=0;i<n-1;i++)for(let j=0;j<n-1;j++){
    ctx.fillStyle=heatColor((v[i*n+j]+v[(i+1)*n+j]+v[i*n+j+1]+v[(i+1)*n+j+1])/4,min,max);
    ctx.fillRect(X(i/(n-1)),Y((j+1)/(n-1)),area.w/(n-1)+.5,area.h/(n-1)+.5);
  }
  // Marching squares on the displayed RBF grid. Saddle cases are split into
  // two segments; these contours are illustrative proposals, not certificates.
  for(const level of [7.5,15,22.5,27.5]){
    ctx.beginPath();
    for(let i=0;i<n-1;i++)for(let j=0;j<n-1;j++){
      const points=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]],values=points.map(([x,y])=>v[x*n+y]),cross=[];
      for(let edge=0;edge<4;edge++){
        const next=(edge+1)%4,a=values[edge]-level,c=values[next]-level;
        if((a<=0&&c>0)||(a>0&&c<=0)){
          const t=a/(a-c);cross.push([X((points[edge][0]+t*(points[next][0]-points[edge][0]))/(n-1)),Y((points[edge][1]+t*(points[next][1]-points[edge][1]))/(n-1))]);
        }
      }
      for(let q=0;q+1<cross.length;q+=2){ctx.moveTo(...cross[q]);ctx.lineTo(...cross[q+1]);}
    }ctx.strokeStyle="rgba(255,255,255,.83)";ctx.lineWidth=1.25;ctx.stroke();
  }
  ctx.fillStyle="rgba(12,53,53,.34)";
  for(const row of atlas.observations){ctx.beginPath();ctx.arc(X(row.normalized_x[0]),Y(row.normalized_x[1]),1.8,0,Math.PI*2);ctx.fill();}
  ctx.font="11px Segoe UI, Arial";ctx.textAlign="center";
  for(const result of state.data.catalog){const [x,y]=result.spectrum.normalized_x;ctx.beginPath();ctx.arc(X(x),Y(y),4.2,0,Math.PI*2);ctx.fillStyle="#fff";ctx.fill();ctx.strokeStyle="#286359";ctx.lineWidth=1.5;ctx.stroke();ctx.fillStyle="#173d3d";ctx.fillText(`${result.target_gap_GHz}`,X(x),Y(y)-10);}
  if(validSides()){
    const sides=getSides(),x=(sides[0]-b[0][0])/(b[0][1]-b[0][0]),y=(sides[1]-b[1][0])/(b[1][1]-b[1][0]);
    ctx.beginPath();ctx.arc(X(x),Y(y),7,0,Math.PI*2);ctx.strokeStyle="#152f37";ctx.lineWidth=2;ctx.stroke();ctx.beginPath();ctx.arc(X(x),Y(y),2.4,0,Math.PI*2);ctx.fillStyle="#152f37";ctx.fill();
  }
  ctx.fillStyle="#64767c";ctx.font="11px Segoe UI, Arial";
  for(let i=0;i<5;i++){const t=i/4;ctx.textAlign="center";ctx.fillText(fmt(b[0][0]+t*(b[0][1]-b[0][0]),1),X(t),area.y+area.h+20);ctx.textAlign="right";ctx.fillText(fmt(b[1][0]+t*(b[1][1]-b[1][0]),1),area.x-12,Y(t)+4);}
  ctx.textAlign="center";ctx.fillText("L1 (μm)",area.x+area.w/2,area.y+area.h+44);
  ctx.save();ctx.translate(18,area.y+area.h/2);ctx.rotate(-Math.PI/2);ctx.fillText("L2 (μm)",0,0);ctx.restore();
  for(let i=0;i<area.h;i++){ctx.fillStyle=heatColor(max-(max-min)*i/area.h,min,max);ctx.fillRect(607,area.y+i,9,1.5);}
  ctx.textAlign="left";ctx.font="9px Segoe UI, Arial";ctx.fillStyle="#64767c";ctx.fillText(fmt(max,1),621,area.y+5);ctx.fillText(fmt(min,1),621,area.y+area.h);ctx.save();ctx.translate(638,area.y+area.h/2);ctx.rotate(-Math.PI/2);ctx.textAlign="center";ctx.fillText("Predicted signed gap (GHz)",0,0);ctx.restore();
  state.atlasArea=area;
}
function atlasCoordinates(event) {
  const rect=$("atlas").getBoundingClientRect(),area=state.atlasArea;
  const px=(event.clientX-rect.left)*660/rect.width,py=(event.clientY-rect.top)*385/rect.height;
  const x=(px-area.x)/area.w,y=1-(py-area.y)/area.h;
  if(x<0||x>1||y<0||y>1)return null;
  return [x,y];
}

async function api(path,body) {
  const response=await fetch(path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"Content-Type":"application/json","X-Studio-Token":state.data.csrf_token},body:JSON.stringify(body)});
  const value=await response.json();if(!response.ok)throw new Error(value.error||`HTTP ${response.status}`);return value;
}
function setBusy(busy) {
  $("design-fields").disabled=busy;$("run").disabled=busy;$("mode-forward").disabled=busy;$("mode-inverse").disabled=busy;if($("solver"))$("solver").disabled=busy;
  document.querySelectorAll(".example").forEach(button=>button.disabled=busy);
}
function renderJob(job) {
  $("job-panel").hidden=false;
  const terminal=["complete","failed","cancelled","timed_out"].includes(job.status);
  const isGp=job.request.solver==="gp";
  $("run-indicator").hidden=terminal;
  text("run-indicator",`${job.request.mode==="inverse"?"Inverse search":"Forward evaluation"} (${isGp?"GP":"PWE"}) in progress · ${job.phase} · elapsed ${fmt(job.elapsed_seconds/60,1)} min.`);
  text("job-title",job.phase);text("job-copy",`${job.request.mode==="inverse"?"Inverse search":"Forward evaluation"} · ${isGp?"GP surrogate":job.request.device.toUpperCase()+" PWE"} · elapsed ${fmt(job.elapsed_seconds/60,1)} min`);
  $("job-progress").value=isGp?(terminal?job.path_points_total:Math.round(job.path_points_total/2)):job.path_points_done;
  text("job-detail",isGp?"Evaluating frozen 184-point GP surrogate (zero PWE solves).":(job.current_cutoff?`M${job.current_cutoff} · ${job.path_points_done}/${job.path_points_total} k points in current spectrum · ${job.evaluations.filter(e=>!e.cached).length} fresh evaluations complete. Matrix assembly and checks also take time.`:"Verifying saved numerical evidence and implementation hashes. No synthetic progress estimate."));
  $("cancel").hidden=terminal;
}
async function pollJob() {
  if(!state.job)return;
  try {
    const job=await api(`/api/jobs/${state.job}`);renderJob(job);
    if(["complete","failed","cancelled","timed_out"].includes(job.status)){
      state.job=null;setBusy(false);
      if(job.result){applyResult(job.result);message(job.result.success===false?"Search finished without satisfying all acceptance checks. This target remains unresolved; it is not proved infeasible.":"");}
      else message(job.error||job.phase);
      return;
    }
  } catch(error) {message(`Connection interrupted: ${error.message}. The server may still be computing. Reconnecting; do not start a duplicate job.`);}
  state.poll=setTimeout(pollJob,2000);
}
function download(name,content,type) {
  const url=URL.createObjectURL(new Blob([content],{type})),link=document.createElement("a");link.href=url;link.download=name;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function exportSVG(id,name) {
  const copy=$(id).cloneNode(true);copy.setAttribute("xmlns",NS);copy.removeAttribute("tabindex");
  const hover=copy.querySelector("#hover-line");if(hover)hover.remove();
  const desc=svgNode("desc",{},id==="band-chart"?`Sampled-path PWE spectrum, not full-Brillouin-zone or continuum certification. Source: ${state.result.source}. L1=${state.result.spectrum.sides_um[0]} μm, L2=${state.result.spectrum.sides_um[1]} μm.`:`Ideal para geometry preview; L1=${getSides()[0]} μm, L2=${getSides()[1]} μm. Dielectric epsilon 9, air epsilon 1; lattice a=242.5 μm. Parent triangle intersected with radius L/(1.5 sqrt(3)) disk.`);copy.prepend(desc);
  download(name,new XMLSerializer().serializeToString(copy),"image/svg+xml");
}

$("mode-forward").addEventListener("click",()=>setMode("forward"));$("mode-inverse").addEventListener("click",()=>setMode("inverse"));
if($("solver"))$("solver").addEventListener("change",()=>setSolver($("solver").value));
for(const id of ["l1","l2"]){
  $(id).addEventListener("input",()=>{if($(id).value!=="")$(id+"-range").value=$(id).value;geometryChanged();});
  $(id+"-range").addEventListener("input",()=>{$(id).value=$(id+"-range").value;geometryChanged();});
}
$("present").addEventListener("click",()=>{const active=document.body.classList.toggle("presentation");$("present").setAttribute("aria-pressed",String(active));$("present").replaceChildren(document.createTextNode(active?"↙ Exit presentation":"⛶ Presentation view"));});
$("band-chart").addEventListener("pointermove",event=>{if(!state.chart)return;const rect=$("band-chart").getBoundingClientRect(),x=(event.clientX-rect.left)*660/rect.width;inspectBand(Math.round((x-state.chart.plot.x)/state.chart.plot.w*(state.chart.k.length-1)));});
$("band-chart").addEventListener("pointerleave",()=>{if($("hover-line"))$("hover-line").setAttribute("visibility","hidden");});
$("band-chart").addEventListener("keydown",event=>{if(["ArrowLeft","ArrowRight"].includes(event.key)){event.preventDefault();inspectBand(state.hoverIndex+(event.key==="ArrowRight"?1:-1));}});
$("atlas").addEventListener("click",event=>{if(!state.data||state.job)return;const point=atlasCoordinates(event);if(!point)return;const b=state.data.bounds_um;setSides(point.map((x,i)=>b[i][0]+x*(b[i][1]-b[i][0])));$("start-method").value="manual";text("atlas-readout","Geometry selected. Run forward to evaluate it, or use it as the manual inverse start.");});
$("atlas").addEventListener("pointermove",event=>{if(!state.data)return;const point=atlasCoordinates(event);if(!point)return;const b=state.data.bounds_um,n=state.data.atlas.size,index=Math.round(point[0]*(n-1))*n+Math.round(point[1]*(n-1));text("atlas-readout",`L1 ${fmt(b[0][0]+point[0]*(b[0][1]-b[0][0]),2)} μm · L2 ${fmt(b[1][0]+point[1]*(b[1][1]-b[1][0]),2)} μm · nearest-grid proposal ${fmt(state.data.atlas.gaps_GHz[index],2)} GHz (not verified)`);});
$("export-cell").addEventListener("click",()=>{if(!validSides()){message("Enter valid side lengths before exporting the cell.");return;}exportSVG("unit-cell","pwe-unit-cell.svg");});
$("export-band").addEventListener("click",()=>exportSVG("band-chart",`bands-${state.result.spectrum.cutoff}.svg`));
$("export-json").addEventListener("click",()=>download(`pwe-result-${state.result.id}.json`,JSON.stringify(state.result,null,2),"application/json"));
$("run-form").addEventListener("submit",async event=>{
  event.preventDefault();if(state.job)return;if(!validSides()){$("run-form").reportValidity();return;}
  const request={mode:state.mode,solver:state.solver,sides_um:getSides(),runtime_minutes:Number($("budget").value),acknowledge:$("acknowledge").checked};
  if(state.solver==="pwe")request.device=$("device").value;
  if(state.mode==="inverse")Object.assign(request,{target_edges_GHz:[Number($("target").value),Number($("target-upper").value)],start:$("start-method").value});
  setBusy(true);message("");
  try{const job=await api("/api/jobs",request);state.job=job.id;renderJob(job);pollJob();}catch(error){setBusy(false);message(error.message);}
});
$("cancel").addEventListener("click",async()=>{if(!state.job)return;$("cancel").disabled=true;try{renderJob(await api(`/api/jobs/${state.job}/cancel`,{}));}catch(error){message(error.message);}finally{$("cancel").disabled=false;}});

async function initialize() {
  try {
    state.data=await api("/api/bootstrap");
    ["l1","l2"].forEach((id,i)=>{const [min,max]=state.data.bounds_um[i];for(const element of [$(id),$(id+"-range")]){element.min=String(min);element.max=String(max);}text(id+"-min",fmt(min,2));text(id+"-max",fmt(max,2));$(id).required=true;});
    for(const device of state.data.devices){const option=document.createElement("option");option.value=device;option.textContent=device==="cuda"?"CUDA · GPU":"CPU";$("device").append(option);}
    $("device").value=state.data.devices.includes("cuda")?"cuda":"cpu";
    text("device-info",state.data.device_label);text("lattice-value",fmt(state.data.config.a_um,1));text("observation-count",`${state.data.atlas.observations.length} PWE observations`);
    setSolver(state.data.default_solver||"gp");setMode("forward");buildExamples();applyResult(state.data.catalog[2]||state.data.catalog[0]);
    $("loading").hidden=true;$("app").hidden=false;
    if(state.data.active_job&&!(["complete","failed","cancelled","timed_out"].includes(state.data.active_job.status))){
      const active=state.data.active_job,request=active.request;
      state.job=active.id;setSolver(request.solver||"gp");setMode(request.mode);setSides(request.sides_um);
      $("device").value=request.device||"cpu";$("budget").value=String(request.runtime_minutes);$("acknowledge").checked=true;
      if(request.mode==="inverse"){$("target").value=String(request.target_edges_GHz?.[0]??"");$("target-upper").value=String(request.target_edges_GHz?.[1]??"");$("start-method").value=request.start;}
      setBusy(true);renderJob(active);pollJob();
    }
    else if(state.data.active_job?.result)applyResult(state.data.active_job.result);
  }catch(error){text("loading","Studio could not load. Keep the launcher running, then reload this page.");message(error.message);}
}
initialize();
