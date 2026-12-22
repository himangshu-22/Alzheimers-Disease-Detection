"use strict";
const $ = id => document.getElementById(id);
const ch = ["F3","F4","C3","C4","P3","P4"];
const samples = [];
const types = ["Control","Alzheimer’s pattern"];
const severity = ["Mild","Moderate","Severe"];
const pad = n => String(n).padStart(2,"0");
const clock = n => "00:"+pad(n);
const plot = $("trace");
let models, sampleIndex=1, second=0, active, playTimer, start=0, span=6, inset=36;
let current = null;
async function resource(file,json=true) {
    const r = await fetch("demo/"+file);
    if (!r.ok) throw Error(file);
    return json ? r.json() : r.text();
}
async function init(){
    models = await Promise.all([1,2].map(i => resource("stage"+i+".json")));
    samples.push(...await Promise.all([1,2,3,4].map(async i=>{
        const [signal,csv] = await Promise.all([resource("signal_"+pad(i)+".json"),resource("sample_"+pad(i)+".csv",false)]);
        const rows = csv.trim().split(/\r?\n/).slice(1).map(row=>row.split(",").map(Number));
        return {signal,csv,rows};
    })));
    const lines = ["1,11 6,11 9,6 12,15 16,4 20,17 24,7 27,12 33,11","1,11 4,11 7,8 10,14 13,3 17,18 20,5 24,14 27,9 30,11 33,11","1,11 4,11 7,3 10,17 13,7 16,12 19,4 22,16 25,8 28,13 33,10","1,11 4,11 7,5 10,16 13,3 16,16 19,5 22,16 25,4 28,16 31,9 33,11"];
    lines.forEach((line,i)=>{
        const b=document.createElement("button");
        b.className="sample";
        b.innerHTML='<svg viewBox="0 0 34 22" aria-hidden="true"><polyline points="'+line+'"/></svg>Sample '+pad(i+1);
        b.onclick=()=>selectSample(i);
        $("samples").append(b);
    });
    selectSample(1);
    new ResizeObserver(draw).observe($("plot"));
}
function selectSample(i) {
    stop();
    active=samples[i]; sampleIndex=i;
    current=classify(models,active.rows);
    [...$("samples").children].forEach((el,j)=>el.setAttribute("aria-pressed",String(i===j)));
    let {first:f,second:s}=current;
    const title1=types[f.winner]||"Inconclusive";
    const title2=s ? (severity[s.winner]||"Inconclusive") : "Skipped";
    const ticks=Array.from({length:24},(_,j)=>'<i class="'+(j<f.max?'on':'')+'"></i>').join('');
    const bars=s?severity.map((label,j)=>'<div class="line '+(s.winner===j?'win':'')+'"><span>'+label+'</span><div class="bar"><i style="width:'+100*s.counts[j]/24+'%"></i></div><strong>'+s.counts[j]+'</strong></div>').join(''):'';
    $("output").innerHTML='<section><div class="stage">Stage 1 · Screening</div><div class="outcome">'+title1+'</div>'+
      '<div class="hint">'+f.max+' of 24 windows voted for this class</div><div class="ticks" aria-hidden="true">'+ticks+'</div></section><hr class="rule">'+
      '<section><div class="stage">Stage 2 · Severity</div><div class="outcome">'+title2+'</div>'+
      (s?'<div class="hint">'+s.max+' of 24 windows voted for this class</div><div class="bars">'+bars+'</div>':'<div class="skipped">Severity is only calculated when the Alzheimer’s pattern wins stage 1.</div>')+'</section>';
    $("csv").setAttribute("aria-label","Download sample "+pad(i+1)+" CSV");
    $("csv").title="Download sample "+pad(i+1)+" CSV";
    seek(0);
}
function seek(i) {
    if(!active) return;
    second=Math.min(23,Math.max(0,Math.floor(i)));
    $("scrub").value=second;
    $("scrub").style.setProperty("--pct",100*second/23+"%");
    $("clock").textContent=clock(second);
    $("window").textContent=clock(second)+"–"+clock(second+1);
    $("prev").disabled=second===0; $("next").disabled=second===23;
    $("scrub").setAttribute("aria-valuetext","Second "+(second+1)+" of 24");
    const bands=["Theta","Alpha","Beta"], ranges=["4–7 Hz","8–12 Hz","13–26 Hz"];
    $("powers").innerHTML=bands.map((name,b)=>'<tr><th scope="row">'+name+'<small>'+ranges[b]+'</small></th>'+ch.map((_,c)=>{
        const v=active.rows[second][3*c+b];
        return '<td style="background:rgba(14,162,143,'+Math.min(.26,.02+v/950)+')">'+v.toFixed(2)+'</td>';
    }).join("")+'</tr>').join("");
    draw();
}
function draw(){
    if(!active) return;
    const w=plot.clientWidth,h=plot.clientHeight,dpr=Math.min(window.devicePixelRatio||1,3);
    if(!w||!h) return;
    plot.width=Math.round(w*dpr); plot.height=Math.round(h*dpr);
    const ctx=plot.getContext("2d");
    ctx.scale(dpr,dpr);
    inset=w<440?29:37;
    span=w<440?3:6;
    start=Math.floor(second/span)*span;
    const width=w-inset-8,cell=width/span,height=h-27,dy=height/6;
    const offset=inset+cell*(second-start);
    ctx.fillStyle="rgba(84,236,204,.095)";
    ctx.fillRect(offset,0,cell,height);
    ctx.fillStyle="#5de3c6";ctx.fillRect(offset,0,1.5,height);
    ctx.font="13px ui-monospace, Consolas, monospace"; ctx.textBaseline="middle";
    for(let j=0;j<=span*4;j++){
        const x=inset+cell*j/4;
        ctx.fillStyle=j%4===0?"#a9daf42d":"#a9daf410";ctx.fillRect(x,0,1,height);
        if(j%4===0) {
            ctx.fillStyle="#b5cbd9";
            ctx.textAlign=j===span*4?"right":j===0?"left":"center";
            ctx.fillText((start+j/4)+"s",x,h-8);
        }
    }
    ch.forEach((label,c)=>{
        const y=dy*(c+.5);
        const color=["#5bedd0","#5bedd0","#76d8f5","#76d8f5","#a0acff","#a0acff"][c];
        ctx.fillStyle="#b4d9ff1a";ctx.fillRect(inset,y,width,1);
        ctx.fillStyle=color;ctx.textAlign="left";ctx.fillText(label,3,y);
        ctx.lineWidth=w<450?1.1:1.25;ctx.strokeStyle=color;ctx.lineJoin="round";
        ctx.beginPath();
        for(let p=0;p<span*128;p++){
            const v=active.signal[c][start*128+p];
            const x=inset+p*width/(span*128-1);
            const y1=y-Math.max(-.46,Math.min(.46,v/1120))*dy;
            if (!p) ctx.moveTo(x,y1); else ctx.lineTo(x,y1);
        }
        ctx.stroke();
    });
}
function stop(){
    clearInterval(playTimer);playTimer=null;
    $("playicon").setAttribute("href","#play");
    $("toggle").title="Play signal";
    $("toggle").setAttribute("aria-label","Play signal");
}
$("toggle").onclick=()=>{
    if (!active) return;
    if(playTimer) return stop();
    if(second===23) seek(0);
    $("playicon").setAttribute("href","#pause");
    $("toggle").title="Pause signal";$("toggle").setAttribute("aria-label","Pause signal");
    playTimer=setInterval(()=>{if(second===23) stop();else seek(second+1)},1000);
};
$("scrub").oninput=e=>{stop();seek(+e.target.value)};
$("prev").onclick=()=>{stop();seek(second-1)};
$("next").onclick=()=>{stop();seek(second+1)};
plot.onclick=e=>{stop();seek(start+Math.min(span-1,Math.max(0,Math.floor((e.offsetX-inset)*span/(plot.clientWidth-inset-8)))))};
function save(data,type,ext) {
    const u=URL.createObjectURL(new Blob([data],{type}));
    const a=document.createElement("a");a.href=u;a.download="synthetic_eeg_"+pad(sampleIndex+1)+ext;
    document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),5000);
}
$("csv").onclick=()=>{if(active) save(active.csv,"text/csv;charset=utf-8",".csv")};
$("report").onclick=()=>{
    if(!current) return;
    const f=current.first,s=current.second;
    const data=["EEG Lab | Synthetic sample "+pad(sampleIndex+1),"Educational simulation only. No patient data or clinical diagnosis.",
    "Artificial training labels. These counts are votes, not probabilities or accuracy.",
    "24 one-second windows | 6 channels | 18 features | XGBoost","",
    "Stage 1: "+(types[f.winner]||"Inconclusive"),...types.map((v,i)=>v+": "+f.counts[i]+" / 24"),"",
    "Stage 2: "+(s?(severity[s.winner]||"Inconclusive"):"Skipped"),...(s?severity.map((v,i)=>v+": "+s.counts[i]+" / 24"):[]),"",
    "Second,Screening,Severity",...f.predictions.map((v,i)=>[i+1,types[v],s?severity[s.predictions[i]]:"Skipped"].join(","))];
    save(data.join("\r\n"),"text/plain;charset=utf-8","_report.txt");
};
$("help").onclick=$("method").onclick=()=>{stop();$("modal").showModal()};
document.querySelector(".close").onclick=()=>$("modal").close();
$("modal").addEventListener("click",e=>{if(e.target===$("modal")&&e.clientX<$("modal").getBoundingClientRect().left)$("modal").close()});
init().catch(()=>{$("error").hidden=false; $("report").disabled=$("csv").disabled=$("toggle").disabled=true});

