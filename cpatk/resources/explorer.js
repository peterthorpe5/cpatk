(() => {
  "use strict";
  const root = document.currentScript.closest(".cp-map");
  const find = selector => root.querySelector(selector);
  const {fields, points, variance} = JSON.parse(find("[data-profiles]").textContent);
  const canvas = find("canvas"), ctx = canvas.getContext("2d");
  const field = find("[data-field]"), group = find("[data-group]"), query = find("[data-query]");
  const tip = find(".map-tooltip");
  const palette = ["#007569","#d56827","#465ba0","#a94672","#69912f","#1d84b2","#945cb0","#916340"];
  const element = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  const limits = axis => {
    let lo = Infinity, hi = -Infinity;
    for (const p of points) {lo = Math.min(lo,p[axis]); hi = Math.max(hi,p[axis]);}
    const pad = (hi-lo)*.06 || 1;
    return [lo-pad,hi+pad];
  };
  const [xmin,xmax] = limits(1), [ymin,ymax] = limits(2);
  let visible = [], positions = [], selected, colours, values;
  fields.slice(3).forEach((label, i) => field.add(new Option(label, String(i+3))));
  const fieldIndex = () => Number(field.value);
  function inspect(p) {
    const dl = find("dl");
    dl.replaceChildren();
    if (!p) { dl.append(element("dt","No match")); return; }
    for (const i of [...fields.keys()].slice(3).concat([0,1,2])) {
      const value = (i===1 || i===2) ? p[i].toPrecision(5) : p[i];
      dl.append(element("dt",fields[i]),element("dd",value));
    }
  }
  function paint() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(3,window.devicePixelRatio || 1);
    canvas.width = w*ratio; canvas.height = h*ratio; ctx.scale(ratio,ratio);
    const x = v => 60+(v-xmin)/(xmax-xmin)*(w-78);
    const y = v => h-50-(v-ymin)/(ymax-ymin)*(h-68);
    ctx.font = "12px system-ui"; ctx.fillStyle = "#38565d";
    for (let i=0; i<=4; i++) {
      const xv = xmin+(xmax-xmin)*i/4, yv=ymin+(ymax-ymin)*i/4;
      ctx.strokeStyle="#dbe7e6";
      ctx.beginPath(); ctx.moveTo(x(xv),18); ctx.lineTo(x(xv),h-50);
      ctx.moveTo(60,y(yv)); ctx.lineTo(w-18,y(yv)); ctx.stroke();
      ctx.textAlign="center"; ctx.fillText(Number(xv.toPrecision(3)),x(xv),h-31,49);
      ctx.textAlign="right";ctx.fillText(Number(yv.toPrecision(3)),54,y(yv)+4,35);
    }
    ctx.font="600 13px system-ui"; ctx.textAlign="center";
    ctx.fillText("PC1 ("+variance[0]+")",w/2+21,h-6);
    ctx.save();ctx.translate(12,h/2-15);ctx.rotate(-Math.PI/2);
    ctx.fillText("PC2 ("+variance[1]+")",0,0);ctx.restore();
    positions=visible.map(p=>[x(p[1]),y(p[2]),p]);
    ctx.globalAlpha=visible.length>900?.65:.9;
    for (const [a,b,p] of positions) {
      ctx.beginPath(); ctx.arc(a,b,visible.length>900?2.65:4.3,0,Math.PI*2);
      ctx.fillStyle=colours.get(p[fieldIndex()]);ctx.fill();
    }
    ctx.globalAlpha=1;
    if(selected) {
      ctx.beginPath();ctx.arc(x(selected[1]),y(selected[2]),7,0,Math.PI*2);
      ctx.lineWidth=2;ctx.strokeStyle="#101d2e";ctx.stroke();
    }
  }
  function update() {
    const i=fieldIndex(), needle=query.value.toLowerCase().trim();
    visible=points.filter(p=>(!group.value || p[i]===values[Number(group.value)-1]) &&
      (!needle || p.slice(3).some(s=>s.toLowerCase().includes(needle)) || String(p[0])===needle));
    const frequencies=new Map();
    for(const p of visible) frequencies.set(p[i],(frequencies.get(p[i])||0)+1);
    find(".map-total").textContent=visible.length.toLocaleString("en-GB")+" of "+
      points.length.toLocaleString("en-GB")+" profiles";
    const key=find(".map-key");key.replaceChildren();
    for(const [name,count] of [...frequencies].sort((a,b)=>b[1]-a[1])) {
      const line=element("button",""), swatch=element("i",""), track=element("span","");
      const value=String(values.indexOf(name)+1), share=100*count/visible.length;
      line.type="button";
      line.title=name+" · "+share.toFixed(1)+"% of visible profiles";
      line.setAttribute("aria-pressed",String(group.value===value));
      swatch.style.backgroundColor=colours.get(name);
      swatch.style.width=share+"%";
      track.append(swatch);
      line.append(element("span",name),track,element("b",count));
      line.onclick=()=>{
        group.value=group.value===value?"":value;
        update();
        group.focus({preventScroll:true});
      };
      key.append(line);
    }
    selected=visible[0]; tip.hidden=true;
    find("[data-save]").disabled=!selected;
    inspect(selected);paint();
  }
  function recolour() {
    values=[...new Set(points.map(p=>p[fieldIndex()]))].sort((a,b)=>a.localeCompare(b,"en",{numeric:true}));
    colours=new Map(values.map((v,i)=>[v,palette[i]||"hsl("+(i*137.5%360)+" 56% 40%)"]));
    group.replaceChildren(new Option("All groups",""));
    values.forEach((v,i)=>group.add(new Option(v,String(i+1))));
    update();
  }
  function hit(e) {
    let best=144, picked;
    for(const [a,b,p] of positions) {
      const d=(a-e.offsetX)**2+(b-e.offsetY)**2;
      if(d<best) {best=d;picked=p;}
    }
    return picked;
  }
  canvas.onpointermove=e=>{
    const p=hit(e);tip.hidden=!p;
    if(!p) return;
    tip.textContent=fields.slice(3,9).map((v,i)=>v+"  "+p[i+3]).join("\n");
    tip.style.left=Math.max(0,Math.min(canvas.clientWidth-tip.offsetWidth,e.offsetX+14))+"px";
    tip.style.top=Math.max(0,Math.min(canvas.clientHeight-tip.offsetHeight,e.offsetY+14))+"px";
  };
  canvas.onpointerleave=()=>{tip.hidden=true;};
  canvas.onclick=e=>{const p=hit(e);if(p){selected=p;inspect(p);paint();}};
  canvas.onkeydown=e=>{
    if(!visible.length || !["ArrowLeft","ArrowRight","ArrowDown","ArrowUp"].includes(e.key))return;
    e.preventDefault();
    const change=["ArrowLeft","ArrowUp"].includes(e.key)?-1:1;
    selected=visible[(visible.indexOf(selected)+visible.length+change)%visible.length];
    inspect(selected);paint();
  };
  find("[data-save]").onclick=()=>{
    const safe=value=>{
      if(typeof value==="number")return String(value);
      const s=String(value).replace(/[\r\n\t]/g," ");
      return /^\s*[=+@-]/.test(s)?"'"+s:s;
    };
    const text=[fields,...visible].map(row=>row.map(safe).join("\t")).join("\n")+"\n";
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([text],{type:"text/tab-separated-values;charset=utf-8"}));
    a.download="CPATK_displayed_profiles.tsv";a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  field.onchange=recolour;group.onchange=update;query.oninput=update;
  find("[data-reset]").onclick=()=>{field.value="3";query.value="";recolour();};
  find(".map-tool").hidden=false;
  recolour();
  if(window.ResizeObserver)new ResizeObserver(paint).observe(canvas);
  else window.addEventListener("resize",paint);
})();
