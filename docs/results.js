/* Show the same checkpoint averages as the paper, without ever ranking rounded cells. */
"use strict";

function showComparison(){
  const view=data.comparison;
  for(const id of ["scores","checks","predictions","reproduce"])byId(id).hidden=!view?.test;
  if(!view?.test)return;
  byId("mainFinding").textContent=view.headline;
  byId("scoreScope").textContent=view.seeds+" training seeds · Final checkpoints";
  const webCaveat=data.audit_sensitivity?.transfer_bytes?
    " Caveat: "+data.audit_sensitivity.transfer_bytes.target_tokens_unseen_pct.toFixed(2)+
    "% of target tokens contain bytes absent from the screened story corpus ("+
    data.audit_sensitivity.transfer_bytes.documents_full_unseen_gt0+"/"+
    data.audit_sensitivity.transfer_bytes.documents_total+
    " full web documents contain such bytes). Among the "+data.audit_sensitivity.transfer_bytes.windows_clean_128+
    " windows with none in prefix or target, masked mHC−hybrid is "+
    data.audit_sensitivity.transfer_bytes.masked_mj_clean128_mean.toFixed(5)+
    " ("+data.audit_sensitivity.transfer_bytes.masked_mj_clean128_pos+"/"+view.seeds+" seeds positive) and block mHC−hybrid is "+
    data.audit_sensitivity.transfer_bytes.block_mj_clean128_mean.toFixed(5)+".":"";
  const blockMSAR=data.runs.filter(r=>r.family==="block" && r.residual==="msar");
  const batch=r=>r.micro+" × "+r.accumulation;
  const batchNote=blockMSAR.length?" Block MSAR ("+blockMSAR.map(r=>r.id).join(", ")+") used "+
    batch(blockMSAR[0])+" vs. "+batch(data.runs.find(r=>r.family==="block" && r.residual==="standard"))+
    " (windows per microbatch × accumulation steps).":"";
  const labels={
    test:[view.documents.toLocaleString("en-US")+" TinyStories passages · nats/token",
      "mHC had the lowest mean loss for both diffusion models. Autoregression with MSAR had the lowest loss overall."],
    web:[view.transfer.toLocaleString("en-US")+" FineWeb-Edu documents · nats/token",data.pairwise.transfer+webCaveat],
    minutes:["Active minutes per run · including validation",
      "Plain residuals had the shortest mean training time. The hybrid took longer than mHC alone for both diffusion objectives."+batchNote]
  };
  const choices=byId("scores").querySelectorAll("[data-metric-view]");
  function select(key){
    for(const button of choices)button.setAttribute("aria-pressed",String(key===button.dataset.metricView));
    const grid=view[key];
    showTable("scoreGrid",grid);
    const rows=byId("scoreGrid").tBodies[0].rows;
    grid.best.forEach((best,column)=>{
      const cell=rows[best].cells[column+1];
      cell.classList.add("lowest");
      cell.setAttribute("aria-label",cell.textContent+", lowest in column");
    });
    byId("scoreKey").textContent=labels[key][0]+". Lower is better.";
    byId("scoreReading").textContent=labels[key][1];
  }
  for(const choice of choices)choice.onclick=()=>select(choice.dataset.metricView);
  select([...choices].find(el=>el.getAttribute("aria-pressed")==="true").dataset.metricView);
  showTable("probeRows",view.probes);
  byId("templateNote").textContent=data.template_note || "";
  showTable("interventionRows",view.interventions);
  byId("probeScope").textContent="Masked models, seed "+view.seed+". A pair counts only if both answers are correct. Recall asks for a stated fact. Deduction links an object to its container and then to a location. The last column isolates deduction pairs with both candidate locations present. Higher accuracy is better.";
  byId("intactScore").textContent="The original T01 checkpoint scored "+view.interventions.intact+" nats per target token on validation. A positive change means higher mean loss on the reference continuations. The intervals resample paired passages with the weights fixed.";
  byId("controlReport").href=data.repo+"/blob/main/reports/interventions.md";
  byId("factAudit").href=data.repo+"/blob/main/reports/reviews/06-reasoning-cues.md";
  byId("guideLink").href=data.repo+"/blob/main/docs/guide.md";
  byId("weightsLink").href=view.hub;
  byId("recipe").textContent=view.recipe;
}

// Keep an equivalent still available for people who prefer reduced motion.
// https://www.w3.org/WAI/WCAG22/Understanding/pause-stop-hide.html
function connectMedia(){
  const preference=matchMedia("(prefers-reduced-motion: reduce)");
  const gif=byId("choiceGif"), toggle=byId("gifToggle");
  function motion(enabled){
    gif.src=enabled?gif.dataset.motion:gif.dataset.still;
    toggle.textContent=enabled?"Stop animation":"Play animation";
    toggle.setAttribute("aria-pressed",String(enabled));
  }
  motion(!preference.matches);
  toggle.onclick=()=>motion(toggle.getAttribute("aria-pressed")!=="true");
  preference.addEventListener("change",()=>motion(false));
  const movie=byId("replayMovie"), video=movie.querySelector("video"), button=byId("toggleMovie");
  button.onclick=()=>{
    const opening=movie.hidden;
    const player=byId("pair-playStep");
    if(opening && player.textContent==="Pause")player.click();
    movie.hidden=!opening;
    byId("pairInteractive").hidden=opening;
    button.setAttribute("aria-expanded",String(opening));
    button.textContent=opening?"Return to step-by-step replay":"Watch as video";
    if(opening)video.play().catch(()=>video.focus());
    else video.pause();
  };
}
