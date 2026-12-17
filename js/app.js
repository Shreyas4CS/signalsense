'use strict';
/* =====================================================================
   SignalSense – AI Smart Traffic Lab
   Camera AI : Google MediaPipe ObjectDetector (EfficientDet-Lite0) draws boxes
               + MediaPipe ImageEmbedder (MobileNet-V3) turns each box into numbers
               → KNN or a small Neural Network decides which vehicle it is
   Sound AI  : frequency-band fingerprint from the mic → KNN or Neural Network
   ESP32     : ESP32 over Bluetooth LE (see the ESP32 .ino sketch)
   ===================================================================== */

/* ---------- Bluetooth UUIDs (must match the .ino) ---------- */
const BLE_SVC  = '19b10000-e8f2-537e-4f6c-d104768a1214';
const BLE_CMD  = '19b10001-e8f2-537e-4f6c-d104768a1214';
const BLE_STAT = '19b10002-e8f2-537e-4f6c-d104768a1214';

/* ---------- MediaPipe ---------- */
const MP_VERSIONS = ['0.10.35','0.10.22','0.10.21','0.10.20'];
const DET_MODEL = 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite';
const EMB_MODEL = 'https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite';

const COLORS = ['#FF7A59','#12B5B0','#8B6CFF','#3D6BFF','#22B573','#E86BB8','#FFB020','#F04A5A'];
const VEHICLE_CATS = new Set(['car','truck','bus','motorcycle','bicycle','train','airplane','boat']);

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const uid = () => Math.random().toString(36).slice(2,8) + Date.now().toString(36).slice(-5);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const clamp = (v,a,b) => Math.max(a, Math.min(b, v));
const icon = (id, sz) => `<svg${sz?` width="${sz}" height="${sz}"`:''}><use href="#${id}"/></svg>`;

/* ---------- default settings ---------- */
function defaultSettings(){
  return {
    timing:{green:15, yellow:3, red:15, maxPhase:60},
    servos:[
      {name:'Main gate',  open:90, close:0, mode:'main'},
      {name:'Cross gate', open:90, close:0, mode:'reverse'}
    ],
    servoDef:{open:90, close:0},
    sound:{calib:100, gate:50},
    features:{camera:true, sound:true},
    det:{minScore:35, simThresh:55, maxBoxes:5, anyObject:true, autoAlign:true, motion:true, useJudge:false, jumpMode:'zone'}
  };
}
function defaultRules(){
  return [
    {id:uid(), on:true,  trigger:'cross', line:'any', when:'R', action:'holdRed', sec:1, cool:3},
    {id:uid(), on:true,  trigger:'loud',  db:80,      when:'R', action:'addRed', sec:3, cool:4},
  ];
}

/* ---------- app state ---------- */
const S = {
  vClasses:[], vSamples:[],   // vehicles {id,name,color} / {id,cls,vec,thumb}
  sClasses:[], sSamples:[],   // sounds   {id,name,color} / {id,cls,vec}
  lines:[],                   // {id,name,a:{x,y},b:{x,y},thumb}  (x,y are 0..1)
  settings:defaultSettings(),
  rules:defaultRules(),
  algo:{v:'nn', s:'nn', j:'nn', kv:3, ks:3, kj:3},
  jSamples:[],                // line-jump photos {id,cls:'behind'|'crossed'|'empty',vec,thumb}
  pending:[],
  ignore:[],                  // empty-road spots the AI should ignore {x,y,w,h} 0..1                 // captured photos waiting for a label {id,img,sel}
  mode:'train', step:'line'
};
function deepMerge(base, add){
  if (Array.isArray(base)) return Array.isArray(add) ? base.map((b,i)=> add[i]!==undefined ? deepMerge(b, add[i]) : b) : base;
  if (base && typeof base === 'object'){ const o = {...base}; if (add && typeof add==='object') for (const k in add) o[k] = k in base ? deepMerge(base[k], add[k]) : add[k]; return o; }
  return add === undefined ? base : add;
}

/* =====================================================================
   STORAGE – IndexedDB (data survives refresh until "Forget data")
   ===================================================================== */
const DB = {
  db:null,
  open(){ return new Promise((res,rej)=>{ const r = indexedDB.open('signalsense-db', 2);
    r.onupgradeneeded = () => { const d = r.result; ['vehicles','sounds','lines','jumps'].forEach(n => d.objectStoreNames.contains(n) || d.createObjectStore(n,{keyPath:'id'})); d.objectStoreNames.contains('kv') || d.createObjectStore('kv',{keyPath:'k'}); };
    r.onsuccess = () => { this.db = r.result; res(); }; r.onerror = () => rej(r.error); }); },
  all(store){ return new Promise((res,rej)=>{ if(!this.db) return res([]); const r = this.db.transaction(store).objectStore(store).getAll(); r.onsuccess=()=>res(r.result||[]); r.onerror=()=>rej(r.error); }); },
  run(store, fn){ return new Promise((res,rej)=>{ if(!this.db) return res(); const t = this.db.transaction(store,'readwrite'); fn(t.objectStore(store)); t.oncomplete=()=>res(); t.onerror=()=>rej(t.error); }); },
  put(store, v){ return this.run(store, s => s.put(v)).catch(e=>console.warn(e)); },
  del(store, id){ return this.run(store, s => s.delete(id)).catch(e=>console.warn(e)); },
  kv(k, v){ return this.put('kv', {k, v}); },
  clearAll(){ return Promise.all(['vehicles','sounds','lines','jumps','kv'].map(n => this.run(n, s => s.clear()))); }
};
const saveMeta = () => { DB.kv('vClasses', S.vClasses); DB.kv('sClasses', S.sClasses); DB.kv('algo', S.algo); };
const saveSettingsDB = () => { DB.kv('settings', S.settings); DB.kv('rules', S.rules.map(({_last, ...r}) => r)); };

async function loadAll(){
  try { await DB.open(); } catch(e){ toast('Could not open browser storage – data will not be saved.', 'bad'); return; }
  const [v, s, l, kv, j] = await Promise.all([DB.all('vehicles'), DB.all('sounds'), DB.all('lines'), DB.all('kv'), DB.all('jumps')]);
  S.vSamples = v; S.sSamples = s; S.lines = l; S.jSamples = j;
  for (const o of kv){
    if (o.k==='vClasses') S.vClasses = o.v;
    if (o.k==='sClasses') S.sClasses = o.v;
    if (o.k==='settings'){ S.settings = deepMerge(defaultSettings(), o.v); if (!S.settings.v3){ S.settings.det.minScore=Math.max(35, S.settings.det.minScore); S.settings.v3=true; } if (!S.settings.v4){ S.settings.det.jumpMode='zone'; S.settings.v4=true; } if (!S.settings.v5){ S.settings.det.jumpMode='zone'; S.settings.det.useJudge=false; S.settings.v5=true; } if (S.settings.det.simThresh===75) S.settings.det.simThresh=55; }
    if (o.k==='rules' && Array.isArray(o.v)) S.rules = o.v;
    if (o.k==='algo') S.algo = {...S.algo, ...o.v};
    if (o.k==='pending' && Array.isArray(o.v)) S.pending = o.v;
    if (o.k==='ignore' && Array.isArray(o.v)) S.ignore = o.v;
  }
}

/* =====================================================================
   MACHINE LEARNING – KNN and a tiny Neural Network (pure JavaScript)
   ===================================================================== */
const dot = (a,b) => { let s=0; for (let i=0;i<a.length;i++) s+=a[i]*b[i]; return s; };
function l2(v){ let s=0; for (const x of v) s+=x*x; s=Math.sqrt(s)||1; const o=new Float32Array(v.length); for(let i=0;i<v.length;i++) o[i]=v[i]/s; return o; }

const KNN = {
  predict(vec, samples, k){
    if (!samples.length) return null;
    const sims = samples.map(s => ({c:s.cls, sim:dot(vec, s.vec)})).sort((a,b)=>b.sim-a.sim);
    const top = sims.slice(0, Math.min(k, sims.length)), votes = {};
    top.forEach(t => votes[t.c] = (votes[t.c]||0) + Math.max(t.sim, 1e-3));
    let best=null, bv=-1, tot=0; for (const c in votes){ tot+=votes[c]; if (votes[c]>bv){ bv=votes[c]; best=c; } }
    const probs = {}; for (const c in votes) probs[c] = votes[c]/tot;
    return {cls:best, conf:bv/tot, sim:sims[0].sim, probs};
  }
};

class MLP {   // input → hidden (ReLU) → softmax
  constructor(d, h, c){ this.d=d; this.h=h; this.c=c;
    const r = n => (Math.random()*2-1)*Math.sqrt(6/(n));
    this.W1=Float32Array.from({length:d*h},()=>r(d+h)); this.b1=new Float32Array(h);
    this.W2=Float32Array.from({length:h*c},()=>r(h+c)); this.b2=new Float32Array(c); }
  forward(x){ const {d,h,c,W1,b1,W2,b2}=this, hid=new Float32Array(h), out=new Float32Array(c);
    for (let j=0;j<h;j++){ let s=b1[j]; for (let i=0;i<d;i++) s+=x[i]*W1[i*h+j]; hid[j]=s>0?s:0; }
    let mx=-1e9; for (let k=0;k<c;k++){ let s=b2[k]; for (let j=0;j<h;j++) s+=hid[j]*W2[j*c+k]; out[k]=s; if(s>mx) mx=s; }
    let z=0; for (let k=0;k<c;k++){ out[k]=Math.exp(out[k]-mx); z+=out[k]; } for (let k=0;k<c;k++) out[k]/=z;
    return {hid, out}; }
  async train(X, Y, {epochs=60, lr=.05, onEpoch}={}){
    const {d,h,c,W1,b1,W2,b2}=this, n=X.length, idx=[...Array(n).keys()], gh=new Float32Array(h);
    for (let e=0;e<epochs;e++){
      for (let i=n-1;i>0;i--){ const j=Math.random()*(i+1)|0; [idx[i],idx[j]]=[idx[j],idx[i]]; }
      let loss=0; const a = lr*(1-e/epochs*.7);
      for (const t of idx){ const x=X[t], y=Y[t], {hid,out}=this.forward(x); loss-=Math.log(out[y]+1e-9);
        gh.fill(0);
        for (let k=0;k<c;k++){ const g=out[k]-(k===y?1:0); b2[k]-=a*g; for (let j=0;j<h;j++){ gh[j]+=g*W2[j*c+k]; W2[j*c+k]-=a*(g*hid[j]+1e-4*W2[j*c+k]); } }
        for (let j=0;j<h;j++){ if (hid[j]<=0) continue; const g=gh[j]; b1[j]-=a*g; for (let i=0;i<d;i++) W1[i*h+j]-=a*g*x[i]; }
      }
      if (onEpoch) onEpoch(e+1, loss/n);
      if (e%2===1) await sleep(0);
    }
  }
}

const Brain = {
  v:{mlp:null, classes:[], acc:null, trained:false, stale:true, info:''},
  s:{mlp:null, classes:[], acc:null, trained:false, stale:true, info:''},
  j:{mlp:null, classes:[], acc:null, trained:false, stale:true, info:''}
};
const JCLASSES = [
  {id:'behind',  name:'Waiting behind the line', color:'#22B573', emoji:'🟢'},
  {id:'crossed', name:'Crossed the line',        color:'#F04A5A', emoji:'🔴'},
  {id:'empty',   name:'Road empty',              color:'#8B95B2', emoji:'⚪'}
];
const samplesOf = kind => kind==='v' ? S.vSamples : kind==='s' ? S.sSamples : S.jSamples;
const classesOf = kind => kind==='v' ? S.vClasses : kind==='s' ? S.sClasses : JCLASSES;
const algoOf = kind => S.algo[kind] || 'nn';
const kOf = kind => kind==='v' ? S.algo.kv : kind==='s' ? S.algo.ks : (S.algo.kj||3);
const clsById = (kind,id) => classesOf(kind).find(c=>c.id===id);

function predict(kind, vec){
  const samples = samplesOf(kind).filter(s => clsById(kind, s.cls));
  if (!samples.length) return null;
  const B = Brain[kind];
  if (algoOf(kind)==='nn' && B.mlp && B.classes.length>1 && vec.length===B.mlp.d){
    let nearest=-1; for (const s of samples){ const d=dot(vec,s.vec); if (d>nearest) nearest=d; }
    const {out} = B.mlp.forward(vec); let bi=0; for (let i=1;i<out.length;i++) if (out[i]>out[bi]) bi=i;
    const probs={}; B.classes.forEach((c,i)=>probs[c]=out[i]);
    return {cls:B.classes[bi], conf:out[bi], sim:nearest, probs};
  }
  return KNN.predict(vec, samples, kOf(kind));
}

async function trainKind(kind, onProg){
  const B = Brain[kind], samples = samplesOf(kind).filter(s=>clsById(kind,s.cls));
  const classes = [...new Set(samples.map(s=>s.cls))];
  B.mlp=null; B.classes=classes; B.acc=null; B.trained=false;
  if (!samples.length){ B.info='no data yet'; onProg(1); return; }
  if (algoOf(kind)==='knn' || classes.length<2){
    // KNN "training" = remember every example. We test it with leave-one-out.
    let ok=0; const k=kOf(kind);
    for (let i=0;i<samples.length;i++){ const rest=samples.filter((_,j)=>j!==i); const p=rest.length?KNN.predict(samples[i].vec, rest, k):null; if (p && p.cls===samples[i].cls) ok++; if(i%10===0){ onProg(i/samples.length); await sleep(0);} }
    B.acc = classes.length<2 ? null : ok/samples.length;
    B.info = classes.length<2 ? 'add at least 2 groups' : 'tested by hiding one example at a time';
  } else {
    const X = samples.map(s=>s.vec), Y = samples.map(s=>classes.indexOf(s.cls));
    const h = kind==='s' ? 32 : 24, epochs = kind==='s' ? 120 : 60;
    const mlp = new MLP(X[0].length, h, classes.length);
    await mlp.train(X, Y, {epochs, lr: kind==='s'?.08:.05, onEpoch:(e)=>onProg(e/epochs)});
    let ok=0; X.forEach((x,i)=>{ const {out}=mlp.forward(x); let bi=0; for(let j=1;j<out.length;j++) if(out[j]>out[bi]) bi=j; if(bi===Y[i]) ok++; });
    B.mlp=mlp; B.acc=ok/X.length; B.info=`${epochs} rounds · ${h} hidden neurons`;
  }
  B.trained=true; B.stale=false; onProg(1);
}

/* =====================================================================
   CAMERA + MEDIAPIPE
   ===================================================================== */
const video = $('#video'), ov = $('#ov'), octx = ov.getContext('2d'), freeze = $('#freeze'), fctx = freeze.getContext('2d');
const Cam = { stream:null, facing:'environment', devId:null, on:false };
const MP = { ready:false, loading:null, det:null, emb:null };
let lastTs = 0; const mpTs = () => (lastTs = Math.max(lastTs+1, performance.now()));

function setMpBadge(s){
  const t = {sleep:['','AI vision: sleeping'], load:['load','Loading AI vision…'], ready:['ok','AI vision ready'], fail:['bad','AI vision failed – check internet']}[s];
  ['#mpBadge','#mpBadge2'].forEach(id => { const b=$(id); b.className='badge '+t[0]; b.textContent=t[1]; });
}
function loadMP(){
  if (MP.ready) return Promise.resolve(true);
  if (MP.loading) return MP.loading;
  setMpBadge('load');
  MP.loading = (async () => {
    let vision=null, base='';
    for (const v of MP_VERSIONS){ try { base=`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${v}`; vision = await import(`${base}/vision_bundle.mjs`); break; } catch(e){ vision=null; } }
    if (!vision) throw new Error('download failed');
    const fs = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`);
    const make = async (Cls, opts) => { try { return await Cls.createFromOptions(fs, {...opts, baseOptions:{...opts.baseOptions, delegate:'GPU'}}); } catch(e){ return await Cls.createFromOptions(fs, {...opts, baseOptions:{...opts.baseOptions, delegate:'CPU'}}); } };
    MP.det = await make(vision.ObjectDetector, {baseOptions:{modelAssetPath:DET_MODEL}, runningMode:'VIDEO', scoreThreshold:.05, maxResults:12});
    MP.emb = await make(vision.ImageEmbedder,  {baseOptions:{modelAssetPath:EMB_MODEL}, runningMode:'IMAGE', l2Normalize:true, quantize:false});
    MP.ready = true; setMpBadge('ready'); reembed(); return true;
  })().catch(e => { console.error(e); MP.loading=null; setMpBadge('fail'); if (Date.now()-(MP.failT||0)>15000){ MP.failT=Date.now(); toast('Could not load Google MediaPipe. Check the internet connection and try again.', 'bad'); } return false; });
  return MP.loading;
}

async function camStart(){
  try{
    const v = Cam.devId ? {deviceId:{exact:Cam.devId}} : {facingMode:{ideal:Cam.facing}};
    Cam.stream = await navigator.mediaDevices.getUserMedia({video:{...v, width:{ideal:1280}, height:{ideal:720}}, audio:false});
    video.srcObject = Cam.stream; await video.play().catch(()=>{});
    Cam.on = true; camUI(); loadMP(); send('SLEEP,0'); logEv('📷 Camera on – traffic signal running', 'var(--green)');
    if (S.mode==='live' && !Photo.on){ if (video.readyState>=2) startCalibration(); else video.addEventListener('loadeddata', startCalibration, {once:true}); }
  } catch(e){ console.error(e); toast('Camera blocked or not found. Allow camera access in the browser.', 'bad'); Cam.on=false; camUI(); }
}
function camStop(){ Cam.stream?.getTracks().forEach(t=>t.stop()); Cam.stream=null; Cam.on=false; video.srcObject=null; tracks=[]; if (!Photo.on && camFeat()){ Hold.on=false; Judge.viol=false; send('SLEEP,1'); logEv('📷 Camera off – traffic signal switched off', 'var(--muted)'); } if (!Photo.on){ Cal.state='idle'; renderCal(); } camUI(); }
async function camFlip(){
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  if (devs.length > 1){
    const curId = Cam.stream?.getVideoTracks()[0]?.getSettings().deviceId;
    const i = devs.findIndex(d=>d.deviceId===curId); Cam.devId = devs[(i+1)%devs.length].deviceId;
  } else { Cam.facing = Cam.facing==='environment' ? 'user' : 'environment'; Cam.devId=null; }
  if (Cam.on){ camStop(); await camStart(); toast('Switched camera', 'ok'); }
  else toast('Camera will use the other lens when you turn it on.');
}
function camUI(){
  $$('[data-act="cam"]').forEach(b => { b.classList.toggle('on', Cam.on); b.classList.toggle('pri', !Cam.on); b.querySelector('span').textContent = Cam.on ? 'Turn camera off' : 'Turn camera on'; b.querySelector('use').setAttribute('href', Cam.on ? '#i-camoff' : '#i-cam'); });
  $('#stageEmpty').classList.toggle('hide', Cam.on || Photo.on || !freeze.classList.contains('hide'));
  const label = Cam.stream?.getVideoTracks()[0]?.label;
  $('#camInfo').textContent = Cam.on ? (label ? label.slice(0,28) : 'Camera on') : 'Camera off';
  $('#camInfo').className = 'badge' + (Cam.on ? ' ok' : '');
}
video.addEventListener('loadedmetadata', () => {
  if (Photo.on) return;
  const w = video.videoWidth||1280, h = video.videoHeight||720;
  ov.width = w; ov.height = h; setStageAR(w, h);
});
/* Live mode can run on the camera OR on uploaded photos ("photo mode"). SRC is whichever is in use. */
const photoC = document.createElement('canvas'); photoC.id='photoC'; photoC.className='hide';
video.insertAdjacentElement('afterend', photoC);   // sits on top of the video, under the AI overlay
let SRC = video;
const Photo = { on:false, list:[], i:0, auto:null };
function setStageAR(w, h){ const st=$('#stage'); st.style.aspectRatio=`${w}/${h}`; st.style.setProperty('--ar', (w/h).toFixed(4)); }
const VW = () => (SRC===video ? video.videoWidth : SRC.width) || ov.width || 1280, VH = () => (SRC===video ? video.videoHeight : SRC.height) || ov.height || 720;

/* crop a box from any image source into a 224×224 square (padded) */
const cropC = Object.assign(document.createElement('canvas'), {width:224, height:224}), cropX = cropC.getContext('2d');
function cropTo(src, box, pad=.12){
  const side = Math.max(box.w, box.h) * (1+pad*2), cx = box.x+box.w/2, cy = box.y+box.h/2;
  cropX.fillStyle='#8a8f99'; cropX.fillRect(0,0,224,224);
  cropX.drawImage(src, cx-side/2, cy-side/2, side, side, 0, 0, 224, 224);
  return cropC;
}
function embedCanvas(c){ const r = MP.emb.embed(c); return l2(r.embeddings[0].floatEmbedding); }
/* photos saved while MediaPipe was switched off have different numbers: redo them from their thumbnails */
async function reembed(){
  const want=embedCanvas(cropC).length;
  const old=[...S.vSamples.map(x=>['vehicles',x]), ...S.jSamples.map(x=>['jumps',x])].filter(([,x])=>x.thumb && (!x.vec || x.vec.length!==want));
  if (!old.length) return;
  for (const [store,x] of old){ try{ const im=new Image(); im.src=x.thumb; await im.decode(); x.vec=embedCanvas(cropTo(im, {x:0,y:0,w:im.naturalWidth,h:im.naturalHeight}, 0)); DB.put(store, x); }catch(e){} }
  Brain.v.stale=true; Brain.j.stale=true; Brain.v.mlp=null; Brain.j.mlp=null; renderCounts(); trainAll(true);
  toast(`Updated ${old.length} saved photo${old.length===1?'':'s'} for MediaPipe – the AI re-learned them`, 'ok');
}
const iou = (a,b) => { const x1=Math.max(a.x,b.x), y1=Math.max(a.y,b.y), x2=Math.min(a.x+a.w,b.x+b.w), y2=Math.min(a.y+a.h,b.y+b.h), i=Math.max(0,x2-x1)*Math.max(0,y2-y1); return i/((a.w*a.h+b.w*b.h-i)||1); };
// a toy vehicle is never a long thin strip (the road / tape), never huge and never a speck
function shapeOk(d, W, H){ const ar=d.w/d.h, A=d.w*d.h; return d.w < W*.55 && d.h < H*.6 && A < W*H*.2 && A > W*H*.0015 && ar < 3.2 && ar > 1/3.2; }
function detect(src, raw){
  const r = MP.det.detectForVideo(src, mpTs()), D = S.settings.det, W = src.videoWidth||src.naturalWidth||src.width, H = src.videoHeight||src.naturalHeight||src.height;
  const minS = D.minScore/100 * (raw ? .6 : 1);
  let out = (r.detections||[]).map(d => ({x:d.boundingBox.originX, y:d.boundingBox.originY, w:d.boundingBox.width, h:d.boundingBox.height, cat:d.categories[0]?.categoryName||'object', score:d.categories[0]?.score||0}))
    .filter(d => d.score >= minS && d.cat!=='person' && (D.anyObject || VEHICLE_CATS.has(d.cat)) && shapeOk(d, W, H));
  // remove duplicate boxes on the same object
  out.sort((a,b)=>b.score-a.score); out = out.filter((d,i)=>out.slice(0,i).every(o=>iou(o,d)<.5));
  // skip spots learned from the empty road (tape edges, shadows, marks …)
  if (!raw && S.ignore.length) out = out.filter(d => S.ignore.every(z => iou(d, {x:z.x*W, y:z.y*H, w:z.w*W, h:z.h*H}) < .35));
  return out;
}
/* "Learn empty road": watch the road with no vehicles for 3 s and remember every false box */
const BgLearn = { until:0, seen:[] , frames:0 };
function learnBackground(){
  if (!Cam.on){ toast('Turn the camera on first 📷'); return; }
  if (!MP.ready){   // no MediaPipe needed: just remember how the empty road looks
    if (SRC===video){ bgCapture(video); LW.base={}; Zone.reset(); toast('Empty road remembered ✔ – vehicles are found by comparing with it', 'ok'); logEv('🛣️ Learned the empty road', 'var(--sun)'); }
    loadMP(); return; }
  BgLearn.until = performance.now()+3000; BgLearn.seen=[]; BgLearn.frames=0; tracks=[];
  toast('Learning the empty road… keep vehicles off the road for 3 seconds 🛣️');
  const b=$('[data-act="learnBg"]'); b.disabled=true; b.innerHTML='<span class="recring" style="border-color:rgba(61,42,0,.3);border-top-color:#3D2A00"></span>Learning…';
}
function bgStep(t){
  const W=VW(), H=VH(); BgLearn.frames++;
  for (const d of detect(SRC, true)){ const z={x:d.x/W, y:d.y/H, w:d.w/W, h:d.h/H}; const m=BgLearn.seen.find(o=>iou(o,z)>.3); if (m){ m.n++; } else BgLearn.seen.push({...z, n:1}); }
  if (t >= BgLearn.until){
    BgLearn.until=0; LW.base={}; if (SRC===video) bgCapture(video);
    const add = BgLearn.seen.filter(z=>z.n >= Math.max(2, BgLearn.frames*.15)).map(({x,y,w,h})=>({x,y,w,h}));
    S.ignore = [...S.ignore, ...add.filter(z=>S.ignore.every(o=>iou(o,z)<.5))]; DB.kv('ignore', S.ignore); renderIgnore();
    const b=$('[data-act="learnBg"]'); b.disabled=false; b.innerHTML=icon('i-road')+'Learn empty road';
    toast(add.length ? `Done! The AI will now ignore ${add.length} empty spot${add.length>1?'s':''} on the road ✔` : 'Road looks clean – nothing to ignore ✔', 'ok');
    logEv(`🛣️ Learned the empty road (${S.ignore.length} spot${S.ignore.length===1?'':'s'} ignored)`, 'var(--sun)');
  }
}
function renderIgnore(){ const b=$('#clearBgBtn'); if (b){ b.classList.toggle('hidden', !S.ignore.length); b.innerHTML = `${icon('i-x')}Forget ${S.ignore.length} ignored spot${S.ignore.length===1?'':'s'}`; } }
function thumbOf(c){ const t = document.createElement('canvas'); t.width=t.height=96; t.getContext('2d').drawImage(c,0,0,96,96); return t.toDataURL('image/jpeg',.72); }

/* =====================================================================
   TRAINING · VEHICLES
   ===================================================================== */
let capBusy=false;
async function captureVehicle(clsId, src){
  if (capBusy) return; capBusy=true;
  try{
    src = src || video;
    if (src===video && !Cam.on){ toast('Turn the camera on first 📷'); return; }
    if (!await loadMP()) return;
    const W = src.videoWidth||src.naturalWidth||src.width, H = src.videoHeight||src.naturalHeight||src.height;
    const c = cropTo(src, {x:0,y:0,w:W,h:H}, 0), vec = embedCanvas(c), thumb = thumbOf(c);
    const s = {id:uid(), cls:clsId, vec, thumb};
    S.vSamples.push(s); DB.put('vehicles', s); Brain.v.stale = true;
    if (src===video){ const f=$('#flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go'); }
    renderV(); renderCounts();
  } catch(e){ console.error(e); toast('Could not capture: '+e.message, 'bad'); }
  finally{ capBusy=false; }
}
/* =====================================================================
   LINE-JUMP AI – looks only at the strip of road around the stop line
   ===================================================================== */
const roiC = Object.assign(document.createElement('canvas'), {width:224, height:224}), roiX = roiC.getContext('2d');
function roiBox(W, H, Lgiven){
  const ln=S.lines[0]; if (!ln && !Lgiven) return {x:0, y:0, w:W, h:H};
  const L=Lgiven || lineOf(ln), xs=[L.a.x*W, L.b.x*W], ys=[L.a.y*H, L.b.y*H], pad=H*.3;
  const x0=Math.max(0, Math.min(...xs)-W*.04), x1=Math.min(W, Math.max(...xs)+W*.04), y0=Math.max(0, Math.min(...ys)-pad), y1=Math.min(H, Math.max(...ys)+pad);
  return {x:x0, y:y0, w:Math.max(8,x1-x0), h:Math.max(8,y1-y0)};
}
// for the live camera use the locked line; for an uploaded photo find the tape inside that photo
function roiFor(src){
  const W=src.videoWidth||src.naturalWidth||src.width, H=src.videoHeight||src.naturalHeight||src.height;
  if (src===SRC) return roiBox(W,H);   // live source: use the locked line
  const ln=S.lines[0], tape=findTape(src, W, H, ln ? lineOf(ln) : null, ln?.pol, ln?.col);
  if (!tape) return roiBox(W,H);
  const L = ln && ln.rel ? {a:fromRel(tape, ln.rel.a, W/H), b:fromRel(tape, ln.rel.b, W/H)} : tape;
  return roiBox(W,H,L);
}
function roiCrop(src){ const b=roiFor(src); roiX.drawImage(src, b.x, b.y, b.w, b.h, 0, 0, 224, 224); return roiC; }
let jBusy=false;
async function captureJump(cls, src){
  if (jBusy) return; jBusy=true;
  try{
    src = src || video;
    if (src===video && !Cam.on){ toast('Turn the camera on first 📷'); return; }
    if (!S.lines.length && src===video) toast('Tip: draw the stop line first (Road line step) so the AI looks at the right place', 'warn');
    if (!await loadMP()) return;
    const c=roiCrop(src), s={id:uid(), cls, vec:embedCanvas(c), thumb:thumbOf(c)};
    S.jSamples.push(s); DB.put('jumps', s); Brain.j.stale=true;
    if (src===video){ const f=$('#flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go'); }
    renderJ(); renderCounts();
  } catch(e){ console.error(e); toast('Could not capture: '+e.message, 'bad'); }
  finally{ jBusy=false; }
}
function renderJ(){
  $('#jList').innerHTML = JCLASSES.map(c=>{ const ss=S.jSamples.filter(x=>x.cls===c.id), shown=ss.slice(-11).reverse();
    return `<div class="cls" style="--c:${c.color}">
      <div class="cls-h"><span class="dot"></span><b>${c.emoji} ${c.name}</b><span class="cnt">${ss.length} photo${ss.length===1?'':'s'}</span></div>
      <div class="thumbs">${shown.map(x=>`<div class="th"><img src="${x.thumb}" alt=""><button data-act="delJS" data-id="${x.id}" title="Remove photo">${icon('i-x')}</button></div>`).join('')}${ss.length>11?`<div class="th more">+${ss.length-11}</div>`:''}${!ss.length?'<em>No photos yet</em>':''}</div>
      <div class="cls-a"><button class="btn sm" style="background:${c.color};color:#fff;border:0;box-shadow:0 4px 0 rgba(0,0,0,.18)" data-jcap="${c.id}">${icon('i-cam')}${c.name}</button>
        <label class="btn sm">${icon('i-up')}Upload<input type="file" accept="image/*" multiple hidden data-jup="${c.id}"></label></div></div>`; }).join('');
}
let jHoldT=null, jHoldI=null;
document.addEventListener('pointerdown', e => { const b=e.target.closest('[data-jcap]'); if (!b) return; e.preventDefault(); const id=b.dataset.jcap; captureJump(id);
  jHoldT=setTimeout(()=>{ jHoldI=setInterval(()=>captureJump(id), 300); }, 400);
  const stop=()=>{ clearTimeout(jHoldT); clearInterval(jHoldI); }; b.addEventListener('pointerleave', stop, {once:true}); document.addEventListener('pointerup', stop, {once:true}); });
document.addEventListener('change', async e => { const up=e.target.closest('[data-jup]'); if (!up) return; const files=[...up.files]; up.value=''; for (const f of files){ const img=await fileToImg(f); await captureJump(up.dataset.jup, img); } });

/* a vehicle went over the stop line (seen by the Line-jump AI or the zone watcher): count it and run the rules.
   who = Judge or Zone – whose .viol keeps the red light held until the road past the line is clear again */
function crossedLine(who, by, ln){
  setStat('cross', Stats.cross+1);
  if (Sig.state==='R'){ setStat('viol', Stats.viol+1); const st=$('#stage'); st.classList.remove('viol'); void st.offsetWidth; st.classList.add('viol'); logEv(`🚨 ${by}: a vehicle crossed the line on RED!`, 'var(--red)'); }
  else logEv(`🚗 ${by}: a vehicle crossed the line`, 'var(--teal)');
  const now=performance.now();
  for (const r of S.rules){
    if (!r.on || r.trigger!=='cross' || (r.when!=='any' && r.when!==Sig.state)) continue;
    if (r.line && r.line!=='any' && ln && r.line!==ln.id) continue;
    if (r.action==='holdRed'){ if (Sig.state==='R'){ who.viol=true; who.rule=r.id; r._last=now; toast('Rule: crossed on RED → red stays on until the vehicle goes back', 'bad'); } continue; }
    if (now-(r._last||-1e9) < (+r.cool||3)*1000) continue; r._last=now; doAction(r, 'cross', {name:ln?.name||'the line', line:ln?.id});
  }
}
/* live: classify the line strip a few times a second, smooth it, and react */
const Judge = { hist:[], state:null, conf:0, last:0, viol:false, rule:null, armed:false, unsureT:0, jumped:false };
function judgeActive(){ return S.settings.det.useJudge && S.settings.det.jumpMode==='both' && S.jSamples.length>0 && new Set(S.jSamples.map(x=>x.cls)).size>=2 && MP.ready; }
function judgeStep(t){
  if (!judgeActive()){ Judge.state=null; return; }
  if (t-Judge.last<300) return; Judge.last=t;
  const p=predict('j', embedCanvas(roiCrop(SRC))); if (!p) return;
  // every reading counts – a low-confidence reading is a "not sure" vote (it never keeps an old answer alive)
  Judge.hist.push(p.conf>=.55 ? p.cls : 'unsure'); if (Judge.hist.length>5) Judge.hist.shift();
  const cnt={}; Judge.hist.forEach(c=>{ cnt[c]=(cnt[c]||0)+1; });
  const top=Object.entries(cnt).sort((a,b)=>b[1]-a[1])[0], next = top && top[1]>=3 ? top[0] : 'unsure';
  Judge.conf=p.conf;
  if (next==='behind' || next==='empty'){ Judge.armed=true; Judge.jumped=false; }   // a new crossing can be counted after this
  // the red-light jumper is still over the line after a "not sure" moment (a hand, glare, a wobble): hold the red again
  // (before, the hold was dropped after 2 s of "not sure" and never came back, so the red counted down with the car still over)
  if (next==='crossed' && Judge.jumped && !Judge.viol && Sig.state==='R' && Judge.rule){
    Judge.viol=true; logEv('⛔ Line-jump AI: the vehicle is still over the line – red stays on', 'var(--red)');
  }
  if (next==='unsure'){ if (!Judge.unsureT) Judge.unsureT=t; } else Judge.unsureT=0;
  // hold ends when the AI no longer says "crossed": straight away for behind/empty, after 2 s of "not sure"
  if (Judge.viol && next!=='crossed' && (next!=='unsure' || t-Judge.unsureT>2000)){
    Judge.viol=false;
    logEv(next==='behind' ? '↩️ Line-jump AI: the vehicle went back behind the line – red can finish now' : next==='empty' ? '✅ Line-jump AI: the road is empty – red can finish now' : '🤔 Line-jump AI is not sure a vehicle is over the line any more – red can finish now', 'var(--green)');
  }
  if (next===Judge.state){ renderHud(); return; }
  Judge.state=next;
  if (next==='crossed' && Judge.armed){   // a vehicle just went over the line (counted once until it goes back)
    Judge.armed=false;
    crossedLine(Judge, 'Line-jump AI', S.lines[0]);
    Judge.jumped = Judge.viol;   // remember it was a red-light jump until the vehicle goes back
  }
  renderHud();
}

/* ---- photo tray: capture now, label later (nothing is detected automatically in training) ---- */
const snapC = document.createElement('canvas');
function capturePhoto(){
  if (!Cam.on){ toast('Turn the camera on first 📷'); return; }
  if (S.step!=='veh') setStep('veh');
  const W=VW(), H=VH(), w=Math.min(480,W), h=Math.round(w*H/W);
  snapC.width=w; snapC.height=h; snapC.getContext('2d').drawImage(video,0,0,w,h);
  S.pending.push({id:uid(), img:snapC.toDataURL('image/jpeg',.85), sel:true});
  const f=$('#flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go');
  savePending(); renderTray();
}
const savePending = () => DB.kv('pending', S.pending);
async function uploadToTray(files){
  let n=0;
  for (const f of files){
    const img=await fileToImg(f), w=Math.min(480, img.naturalWidth), h=Math.round(w*img.naturalHeight/img.naturalWidth);
    snapC.width=w; snapC.height=h; snapC.getContext('2d').drawImage(img,0,0,w,h);
    S.pending.push({id:uid(), img:snapC.toDataURL('image/jpeg',.85), sel:true}); n++;
  }
  if (S.step!=='veh') setStep('veh');
  savePending(); renderTray(); toast(`${n} photo${n===1?'':'s'} added to the tray – tick them and press a group name to label ✔`, 'ok');
}
document.addEventListener('change', e => { const el=e.target; if (el.id==='trayUp' || el.classList.contains('trayUp2')){ const files=[...el.files]; el.value=''; if (files.length) uploadToTray(files); } });

/* 🔍 test a photo: what does the trained AI think? */
async function testPhotos(kind, files){
  const box=$('#testRes-'+kind);
  if (!samplesOf(kind).length){ toast('Train the AI first – there are no examples yet', 'warn'); return; }
  if (!await loadMP()) return;
  const cards=[];
  for (const f of files){
    const img=await fileToImg(f);
    const c = kind==='j' ? roiCrop(img) : cropTo(img, {x:0,y:0,w:img.naturalWidth,h:img.naturalHeight}, 0);
    const vec=embedCanvas(c), thumb=thumbOf(c), p=predict(kind, vec);
    const cls = p && clsById(kind, p.cls), probs = p?.probs || {};
    const bars = classesOf(kind).map(k=>`<div class="br" style="--c:${k.color}"><span>${esc(k.name)}</span><i><b style="width:${Math.round((probs[k.id]||0)*100)}%"></b></i><span class="num">${Math.round((probs[k.id]||0)*100)}%</span></div>`).join('');
    cards.push(`<div class="tcard"><img src="${thumb}" alt=""><div class="grow"><small>${esc(f.name)}</small><b style="color:${cls?cls.color:'inherit'}">${cls ? (cls.emoji?cls.emoji+' ':'')+esc(cls.name) : 'Not sure'}</b><span class="hint">${p?`${Math.round(p.conf*100)}% sure · ${algoName(kind)}`:''}</span><div class="bars">${bars}</div></div></div>`);
  }
  box.innerHTML = `<div class="row" style="margin-bottom:8px"><b style="font-family:var(--fd);font-size:17px">Test result</b><span class="grow"></span><button class="btn sm" data-act="closeTest" data-k="${kind}">Close</button></div>` + cards.join('');
  box.classList.remove('hidden');
}
document.addEventListener('change', e => { const el=e.target.closest('[data-test]'); if (!el) return; const files=[...el.files]; el.value=''; if (files.length) testPhotos(el.dataset.test, files); });

function renderTray(){
  const el=$('#tray'); if (!S.pending.length){ el.innerHTML=''; return; }
  const nSel = S.pending.filter(p=>p.sel).length;
  el.innerHTML = `<div class="tray-h"><b>New photos</b><span class="cnt">${S.pending.length}</span><span class="hint">not labelled yet – tap a photo to tick or untick it</span><span class="grow"></span>
      <button class="btn sm" data-act="trayAll">${nSel===S.pending.length?'Untick all':'Tick all'}</button><button class="btn sm danger" data-act="trayDel"${nSel?'':' disabled'}>${icon('i-trash')}Delete ticked</button></div>
    <div class="note warn" style="margin-bottom:10px;padding:10px 12px;font-size:13.5px"><span class="ni">✂️</span><span><b>Recommended:</b> press ✂ on a photo and drag a box around the vehicle. Then the AI learns the vehicle, not the road. Tip: if the camera doesn't move, draw one box and tick “use this box for all ticked photos”.</span></div>
    <div class="tray-grid">${S.pending.map(p=>`<div class="tp${p.sel?' sel':''}" data-tp="${p.id}"><img src="${p.img}" alt="">${p.box?`<span class="tbox" style="left:${p.box.x*100}%;top:${p.box.y*100}%;width:${p.box.w*100}%;height:${p.box.h*100}%"></span>`:''}<i>${p.sel?icon('i-check'):''}</i><button class="tcrop" data-crop="${p.id}" title="Draw a box around the vehicle">✂</button></div>`).join('')}</div>
    <div class="labelrow">${S.vClasses.length ? `<span class="hint" style="font-weight:700">Label ${nSel} ticked photo${nSel===1?'':'s'} as:</span>` + S.vClasses.map(c=>`<button class="lb" style="--c:${c.color}" data-label="${c.id}"${nSel?'':' disabled'}>${esc(c.name)}</button>`).join('') : `<span class="hint">👇 Add a vehicle group below first, then label these photos.</span>`}</div>`;
}
async function labelPending(clsId){
  const picks = S.pending.filter(p=>p.sel); if (!picks.length){ toast('Tick at least one photo'); return; }
  const c = clsById('v', clsId);
  if (!await loadMP()) return;
  for (const p of picks){
    const img = await new Promise((res,rej)=>{ const i=new Image(); i.onload=()=>res(i); i.onerror=rej; i.src=p.img; });
    const W=img.naturalWidth, H=img.naturalHeight;
    const cv = p.box ? cropTo(img, {x:p.box.x*W, y:p.box.y*H, w:p.box.w*W, h:p.box.h*H}, .1) : cropTo(img, {x:0,y:0,w:W,h:H}, 0);
    const s = {id:uid(), cls:clsId, vec:embedCanvas(cv), thumb:thumbOf(cv)};
    S.vSamples.push(s); DB.put('vehicles', s);
  }
  S.pending = S.pending.filter(p=>!p.sel); Brain.v.stale=true;
  savePending(); renderTray(); renderV(); renderCounts();
  toast(`${picks.length} photo${picks.length>1?'s':''} labelled as “${esc(c.name)}” ✔`, 'ok');
}

const Crop = { p:null, img:null, box:null, start:null };
async function openCrop(id){
  const p = S.pending.find(x=>x.id===id); if (!p) return;
  const img = await new Promise((res,rej)=>{ const i=new Image(); i.onload=()=>res(i); i.onerror=rej; i.src=p.img; });
  Object.assign(Crop, {p, img, box:p.box?{...p.box}:null, start:null});
  const c=$('#cropC'); c.width=img.naturalWidth; c.height=img.naturalHeight;
  c.style.width = `min(100%, calc(60vh * ${img.naturalWidth/img.naturalHeight}))`;
  $('#cropAll').checked=false; drawCrop(); $('#cropScrim').classList.add('on');
}
function drawCrop(){
  const c=$('#cropC'), x=c.getContext('2d'), W=c.width, H=c.height; x.drawImage(Crop.img,0,0);
  if (Crop.box){ const b=Crop.box;
    x.fillStyle='rgba(27,33,64,.5)'; x.beginPath(); x.rect(0,0,W,H); x.rect(b.x*W,b.y*H,b.w*W,b.h*H); x.fill('evenodd');
    x.strokeStyle='#FF7A59'; x.lineWidth=Math.max(3,W/160); x.strokeRect(b.x*W,b.y*H,b.w*W,b.h*H); }
  $('#cropHint').textContent = Crop.box ? 'Looks good? Press “Use this box”. Drag again to redraw.' : 'Drag on the photo to draw a box around the vehicle.';
}
(function(){
  const c=$('#cropC'), pt=e=>{ const r=c.getBoundingClientRect(); return {x:clamp((e.clientX-r.left)/r.width,0,1), y:clamp((e.clientY-r.top)/r.height,0,1)}; };
  c.addEventListener('pointerdown', e=>{ c.setPointerCapture(e.pointerId); Crop.start=pt(e); });
  c.addEventListener('pointermove', e=>{ if (!Crop.start) return; const q=pt(e), a=Crop.start; Crop.box={x:Math.min(a.x,q.x), y:Math.min(a.y,q.y), w:Math.abs(q.x-a.x), h:Math.abs(q.y-a.y)}; drawCrop(); });
  c.addEventListener('pointerup', ()=>{ Crop.start=null; if (Crop.box && (Crop.box.w<.03 || Crop.box.h<.03)) Crop.box=null; drawCrop(); });
})();

function renderV(){
  const el = $('#vList');
  if (!S.vClasses.length){ el.innerHTML = `<div class="emptyhint">No vehicles yet. Type a name above and press <b>Add vehicle</b> 🚗</div>`; return; }
  el.innerHTML = S.vClasses.map(c => {
    const ss = S.vSamples.filter(s=>s.cls===c.id), shown = ss.slice(-11).reverse();
    return `<div class="cls" style="--c:${c.color}">
      <div class="cls-h"><span class="dot"></span><b>${esc(c.name)}</b><span class="cnt">${ss.length} photo${ss.length===1?'':'s'}</span>
        <button class="x" data-act="delV" data-id="${c.id}" title="Delete this vehicle">${icon('i-trash')}</button></div>
      <div class="thumbs">${shown.map(s=>`<div class="th"><img src="${s.thumb}" alt=""><button data-act="delVS" data-id="${s.id}" title="Remove photo">${icon('i-x')}</button></div>`).join('')}${ss.length>11?`<div class="th more">+${ss.length-11}</div>`:''}${!ss.length?'<em>No photos yet – capture photos and label them “'+esc(c.name)+'”</em>':''}</div>
      <div class="cls-a"><label class="btn sm">${icon('i-up')}Upload photos<input type="file" accept="image/*" multiple hidden data-up="${c.id}"></label></div>
    </div>`; }).join('');
}

/* hold-to-capture */
let holdT=null, holdI=null;
document.addEventListener('pointerdown', e => {
  const b = e.target.closest('[data-cap]'); if (!b) return;
  e.preventDefault(); const id = b.dataset.cap; captureVehicle(id);
  holdT = setTimeout(()=>{ holdI = setInterval(()=>captureVehicle(id), 220); }, 380);
  b.addEventListener('pointerleave', stopHold, {once:true});
});
const stopHold = () => { clearTimeout(holdT); clearInterval(holdI); holdT=holdI=null; };
['pointerup','pointercancel'].forEach(ev => document.addEventListener(ev, stopHold, true));

document.addEventListener('change', async e => {
  const up = e.target.closest('[data-up]'); if (!up) return;
  const files=[...up.files]; up.value=''; if (!files.length) return;
  if (!await loadMP()) return;
  toast(`Adding ${files.length} photo${files.length>1?'s':''}…`);
  for (const f of files){ const img = await fileToImg(f); await captureVehicle(up.dataset.up, img); await sleep(10); }
  toast('Photos added ✔', 'ok');
});
function fileToImg(f){ return new Promise((res,rej)=>{ const i=new Image(); i.onload=()=>res(i); i.onerror=rej; i.src=URL.createObjectURL(f); }); }

/* =====================================================================
   TRAINING · ROAD LINE
   ===================================================================== */
/* ---- find the stop line on the road: the longest thin strip in the picture ----
   The line can be DARK (black tape on a light road) or LIGHT (white tape / paper on a black road).
   pol = 'dark' | 'light' → look only for that kind (what was trained); anything else → try both, keep the best. */
const tapeC = document.createElement('canvas'), tapeX = tapeC.getContext('2d', {willReadFrequently:true});
const POL_NAME = {dark:'black', light:'white', vivid:'coloured', color:'coloured'};
/* a friendly name for a learned tape colour */
function colorName(h){ const d=h*360; return d<15||d>=340?'red':d<40?'orange':d<70?'yellow':d<165?'green':d<200?'cyan':d<255?'blue':d<290?'purple':'pink'; }
const tapeName = ln => ln && ln.pol==='color' && ln.col ? colorName(ln.col.h) : (ln && POL_NAME[ln.pol]) || 'tape';
const hueDist = (a,b) => { const d=Math.abs(a-b)%1; return Math.min(d,1-d); };
function rgbHue(r,g,b){ const mx=Math.max(r,g,b), mn=Math.min(r,g,b), d=mx-mn; if (!d) return 0; let h = mx===r ? ((g-b)/d)%6 : mx===g ? (b-r)/d+2 : (r-g)/d+4; h/=6; return h<0?h+1:h; }
function findTape(src, sw, sh, hint, pol, col){
  const W=200, H=Math.max(40, Math.round(W*sh/sw)); tapeC.width=W; tapeC.height=H; tapeX.drawImage(src,0,0,W,H);
  const px=tapeX.getImageData(0,0,W,H).data, N=W*H, gray=new Uint8Array(N), sat=new Uint8Array(N);
  for (let i=0;i<N;i++){ const r=px[i*4], g=px[i*4+1], b=px[i*4+2], mx=Math.max(r,g,b), mn=Math.min(r,g,b);
    gray[i]=(r*.3+g*.59+b*.11)|0; sat[i]=mx ? ((mx-mn)/mx*255)|0 : 0; }
  // pol: 'dark' / 'light' = black / white tape · 'color' + col = the coloured tape learned from your line · nothing = try all kinds
  const modes = (pol==='dark' || pol==='light') ? [pol] : (pol==='color' && col) ? ['color'] : ['dark','light','vivid'];
  let best=null, hue=null;
  for (const m of modes){
    if (m==='vivid' || m==='color'){   // coloured tape (red, blue, yellow, green …): match by colour, which stays the same in brighter or darker light
      if (!hue){ hue=new Float32Array(N); for (let i=0;i<N;i++) hue[i]=rgbHue(px[i*4],px[i*4+1],px[i*4+2]); }
      const g = smooth(m==='vivid' ? sat.map(v=>255-v)
        : sat.map((v,i)=>{ const close=Math.max(0, 1-hueDist(hue[i], col.h)/.09) * Math.min(1, v/255/Math.max(.12, col.s*.5)); return 255-Math.round(close*255); }), W, H);
      const r = tapeIn(g, W, H, hint);
      if (r && (!best || r.score>best.score)) best={...r, pol:m};
      continue;
    }
    // turn the picture into "how line-like is each pixel" (low = line):
    // dark → plain brightness · light → inverted "whiteness": the more colour a pixel has, the less it counts as white
    // (so a pale / shiny coloured road – red, yellow, green… – is not mistaken for white tape)
    const g = smooth(m==='dark' ? gray : gray.map((v,i)=> 255 - Math.max(0, Math.min(255, v - 4*sat[i]))), W, H);   // smoothing hides sparkles / grain on the road
    const r = tapeIn(g, W, H, hint);
    if (r && (!best || r.score>best.score)) best={...r, pol:m};
  }
  return best;
}
/* soften the picture (5×5 box blur, done in two quick passes) so tiny bright/dark specks on a textured road don't join the tape */
function smooth(g, W, H){
  const t=new Uint16Array(W*H), o=new Uint8Array(W*H), R=2;
  for (let y=0;y<H;y++){ const row=y*W; let acc=0; for (let x=-R;x<=R;x++) acc+=g[row+Math.min(W-1,Math.max(0,x))];
    for (let x=0;x<W;x++){ t[row+x]=acc; acc+=g[row+Math.min(W-1,x+R+1)]-g[row+Math.max(0,x-R)]; } }
  for (let x=0;x<W;x++){ let acc=0; for (let y=-R;y<=R;y++) acc+=t[Math.min(H-1,Math.max(0,y))*W+x];
    for (let y=0;y<H;y++){ o[y*W+x]=acc/25; acc+=t[Math.min(H-1,y+R+1)*W+x]-t[Math.max(0,y-R)*W+x]; } }
  return o;
}
function tapeIn(g, W, H, hint){
  const N=W*H, hist=new Uint32Array(256); let mean=0;
  for (let i=0;i<N;i++){ hist[g[i]]++; mean+=g[i]/N; }
  // Otsu threshold, but never call "mid-grey" a line
  let sum=0; for (let i=0;i<256;i++) sum+=i*hist[i]; let sB=0,wB=0,best=0,T=80;
  for (let i=0;i<256;i++){ wB+=hist[i]; if(!wB) continue; const wF=N-wB; if(!wF) break; sB+=i*hist[i]; const mB=sB/wB, mF=(sum-sB)/wF, v=wB*wF*(mB-mF)**2; if (v>best){ best=v; T=i; } }
  T = Math.min(T, mean*.72);
  // try a few cut levels: a stricter one splits the tape from glare / pale patches touching it; keep the cleanest strip
  let out=null;
  for (const f of [1, .9, .8, .7, .6, .5, .4]){ const r=tapeAt(g, W, H, hint, T*f); if (r && (!out || r.score>out.score)) out=r; }
  return out;
}
function tapeAt(g, W, H, hint, T){
  const N=W*H, lab=new Int32Array(N).fill(-1), comps=[], stack=new Int32Array(N);
  for (let i=0;i<N;i++){ if (g[i]>=T || lab[i]>=0) continue;
    const id=comps.length; let sp=0, n=0, sx=0, sy=0, sxx=0, syy=0, sxy=0; stack[sp++]=i; lab[i]=id;
    while (sp){ const k=stack[--sp], x=k%W, y=(k/W)|0; n++; sx+=x; sy+=y; sxx+=x*x; syy+=y*y; sxy+=x*y;
      if (x>0 && lab[k-1]<0 && g[k-1]<T){ lab[k-1]=id; stack[sp++]=k-1; } if (x<W-1 && lab[k+1]<0 && g[k+1]<T){ lab[k+1]=id; stack[sp++]=k+1; }
      if (y>0 && lab[k-W]<0 && g[k-W]<T){ lab[k-W]=id; stack[sp++]=k-W; } if (y<H-1 && lab[k+W]<0 && g[k+W]<T){ lab[k+W]=id; stack[sp++]=k+W; } }
    comps.push({n, sx, sy, sxx, syy, sxy}); }
  let pick=null, ps=0;
  for (const [id,c] of comps.entries()){ if (c.n < N*.0008) continue;
    const mx=c.sx/c.n, my=c.sy/c.n, a=c.sxx/c.n-mx*mx, b=c.sxy/c.n-mx*my, d=c.syy/c.n-my*my, tr=(a+d)/2, det=Math.sqrt(Math.max(0,tr*tr-(a*d-b*b))), l1=tr+det, l2=Math.max(tr-det,1e-3);
    const elong=Math.sqrt(l1/l2), len=Math.sqrt(12*l1), ang=.5*Math.atan2(2*b, a-d);
    Object.assign(c, {mx, my, l2, len, elong, ang});
    if (c.n < N*.003 || elong<3 || len<W*.15) continue;
    if (Math.sqrt(12*l2) > W*.2) continue;   // a stop line is thin – a wide black road or a big white area is not the line
    let score=len*Math.min(elong,15);
    if (hint){ const hx=(hint.a.x+hint.b.x)/2*W, hy=(hint.a.y+hint.b.y)/2*H, ha=Math.atan2((hint.b.y-hint.a.y)*H,(hint.b.x-hint.a.x)*W);
      const dist=Math.abs(-Math.sin(ang)*(hx-mx)+Math.cos(ang)*(hy-my)); let da=Math.abs(ang-ha)%Math.PI; da=Math.min(da, Math.PI-da);
      score /= (1 + dist/(H*.06) + da*4); }
    if (score>ps){ ps=score; pick={id, mx, my, ang, l2}; } }
  if (!pick) return null;
  const ux=Math.cos(pick.ang), uy=Math.sin(pick.ang); let t0=1e9, t1=-1e9;
  // pieces of the same tape (cut in two by a car on top) lie on the same line – join them
  const ids=new Set([pick.id]), thick=Math.max(3, 3*Math.sqrt(pick.l2));
  comps.forEach((c,id)=>{ if (id===pick.id || c.mx===undefined) return; const pd=Math.abs(-uy*(c.mx-pick.mx)+ux*(c.my-pick.my)); let da=Math.abs(c.ang-pick.ang)%Math.PI; da=Math.min(da,Math.PI-da);
    if (pd<thick && (da<.3 || c.elong<2.5)) ids.add(id); });
  for (let i=0;i<N;i++){ if (!ids.has(lab[i])) continue; const t=(i%W-pick.mx)*ux+(((i/W)|0)-pick.my)*uy; if (t<t0) t0=t; if (t>t1) t1=t; }
  let a={x:(pick.mx+ux*t0)/W, y:(pick.my+uy*t0)/H}, b={x:(pick.mx+ux*t1)/W, y:(pick.my+uy*t1)/H};
  if (a.x>b.x) [a,b]=[b,a];
  return {a, b, score:ps};
}
/* the line used right now (follows the tape live if "auto-align" is on) */
const lineOf = ln => ({a: ln._a || ln.a, b: ln._b || ln.b});
// the stop line is remembered relative to the tape (position along it + distance from it),
// so if the camera moves, tilts or zooms, the line is rebuilt on the tape wherever it is now
function relTo(tape, P, A){ const ax=tape.a.x*A, ay=tape.a.y, ux=(tape.b.x-tape.a.x)*A, uy=tape.b.y-tape.a.y, L=Math.hypot(ux,uy)||1, ex=ux/L, ey=uy/L, dx=P.x*A-ax, dy=P.y-ay; return {t:(dx*ex+dy*ey)/L, o:(-dx*ey+dy*ex)/L}; }
function fromRel(tape, r, A){ const ax=tape.a.x*A, ay=tape.a.y, ux=(tape.b.x-tape.a.x)*A, uy=tape.b.y-tape.a.y, L=Math.hypot(ux,uy)||1, ex=ux/L, ey=uy/L; return {x:(ax+ex*r.t*L-ey*r.o*L)/A, y:ay+ey*r.t*L+ex*r.o*L}; }
function perpTo(L, tape, A){ const nx=(tape.b.x-tape.a.x)*A, ny=tape.b.y-tape.a.y, nl=Math.hypot(nx,ny)||1, mx=(L.a.x+L.b.x)/2, my=(L.a.y+L.b.y)/2; return Math.abs((-ny*(mx-tape.a.x)*A + nx*(my-tape.a.y))/nl); }
const plainLine = ln => { const {_a,_b,_tape,_pend,_off,...rest}=ln; return rest; };
/* Where the stop line goes when the camera has moved a little.
   The tape only tells us how much the picture SHIFTED and TURNED – the line keeps EXACTLY the length
   you drew in Training. (Before, the line was stretched to the tape it found, so a vehicle hiding part
   of the tape, or a tape end in shadow, made the line shorter.) */
function followTape(ln, ref, r, A){
  const P=p=>({x:p.x*A, y:p.y}), U=p=>({x:p.x/A, y:p.y}), nrm=v=>{ const l=Math.hypot(v.x,v.y)||1; return {x:v.x/l, y:v.y/l}; };
  const r0a=P(ref.a), r1a=P(r.a), u0=nrm({x:P(ref.b).x-r0a.x, y:P(ref.b).y-r0a.y}); let u1=nrm({x:P(r.b).x-r1a.x, y:P(r.b).y-r1a.y});
  if (u0.x*u1.x+u0.y*u1.y<0) u1={x:-u1.x, y:-u1.y};
  const th=Math.atan2(u0.x*u1.y-u0.y*u1.x, u0.x*u1.x+u0.y*u1.y), c=Math.cos(th), sn=Math.sin(th);
  const A0=P(ln.a), B0=P(ln.b), M={x:(A0.x+B0.x)/2, y:(A0.y+B0.y)/2};
  const sAl=(M.x-r0a.x)*u0.x+(M.y-r0a.y)*u0.y, F0={x:r0a.x+u0.x*sAl, y:r0a.y+u0.y*sAl};          // the spot on the old tape next to the line
  const t1=(F0.x-r1a.x)*u1.x+(F0.y-r1a.y)*u1.y, F1={x:r1a.x+u1.x*t1, y:r1a.y+u1.y*t1};            // the same spot on the tape now
  const T=Q=>{ const dx=Q.x-F0.x, dy=Q.y-F0.y; return U({x:F1.x+dx*c-dy*sn, y:F1.y+dx*sn+dy*c}); };
  return {a:T(A0), b:T(B0), th};
}
/* keep the line straight ON the tape: same direction as the tape, sitting on its middle
   (or at the same small distance you drew it from the tape), with the length you drew */
function onTape(ln, f, r, A){
  const R0=ln.tapeRef; if (((r.b.x-r.a.x)*(R0.b.x-R0.a.x)*A*A + (r.b.y-r.a.y)*(R0.b.y-R0.a.y)) < 0) r={a:r.b, b:r.a};   // same direction as the saved tape
  const ax=r.a.x*A, ay=r.a.y, ux=(r.b.x-r.a.x)*A, uy=r.b.y-r.a.y, L=Math.hypot(ux,uy)||1, ex=ux/L, ey=uy/L;
  if (ln._off==null){   // how far from the tape's middle the line was drawn (drawn on the tape → 0)
    const R=ln.tapeRef, rx=R.a.x*A, ry=R.a.y, vx=(R.b.x-R.a.x)*A, vy=R.b.y-R.a.y, vl=Math.hypot(vx,vy)||1, mx=(ln.a.x+ln.b.x)/2*A, my=(ln.a.y+ln.b.y)/2;
    const o=(-(mx-rx)*vy+(my-ry)*vx)/vl; ln._off = Math.abs(o)<.04 ? 0 : o;
  }
  const mx=(f.a.x+f.b.x)/2*A, my=(f.a.y+f.b.y)/2, t=(mx-ax)*ex+(my-ay)*ey, cx=ax+ex*t-ey*ln._off, cy=ay+ey*t+ex*ln._off;
  const half=Math.hypot((ln.b.x-ln.a.x)*A, ln.b.y-ln.a.y)/2, dir=((f.b.x-f.a.x)*A*ex+(f.b.y-f.a.y)*ey)<0 ? -1 : 1;
  return {a:{x:(cx-ex*half*dir)/A, y:cy-ey*half*dir}, b:{x:(cx+ex*half*dir)/A, y:cy+ey*half*dir}, th:f.th};
}
function alignLines(force){
  if (!force && !S.settings.det.autoAlign){ LW.lock=true; return; }   // follow switched off: keep the line where it was locked
  // a vehicle on the road may hide part of the tape: then a new position is only trusted when it stays the same for a few looks
  const busy = !force && tracks.some(tr=>tr.missed===0 && tr.seen>=3);
  const A=VW()/VH(); let locked=0;
  for (const ln of S.lines){
    const cur=lineOf(ln); let r=findTape(SRC, VW(), VH(), ln._tape || cur, ln.pol, ln.col); if (!r) continue;
    if (!ln.pol && (r.pol==='dark'||r.pol==='light') && Cal.state!=='calib'){ ln.pol=r.pol; DB.put('lines', plainLine(ln)); }   // older line: remember if it is black or white
    if (!ln.tapeRef){   // older line: remember the tape it sits on the first time we see them together
      if (perpTo(cur, r, A) > .15) continue;
      ln.tapeRef={a:r.a, b:r.b}; DB.put('lines', plainLine(ln));
    }
    const prev=ln._tape;
    if (prev){ const pv={x:(prev.b.x-prev.a.x)*A, y:prev.b.y-prev.a.y}, nv={x:(r.b.x-r.a.x)*A, y:r.b.y-r.a.y};
      if (pv.x*nv.x+pv.y*nv.y<0) r={a:r.b, b:r.a};                    // keep the same direction as before
      const pl=Math.hypot(pv.x,pv.y), nl=Math.hypot(nv.x,nv.y); if (nl<pl*.45 || nl>pl*2.2) continue; }  // sudden big change = not our tape
    const f=onTape(ln, followTape(ln, ln.tapeRef, r, A), r, A);
    let k=prev?.5:1;
    if (Cal.state!=='calib' && Cal.state!=='found' && prev){
      // after locking: a sudden jump (a toy edge, a shadow…) is ignored – unless it stays put for 4 looks in a row,
      // then the camera really moved and the line follows (before, the line could get stuck crooked for good)
      const g=onTape(ln, followTape(ln, ln.tapeRef, prev, A), prev, A);
      const jump = Math.abs(f.th-g.th) > .15 || Math.hypot(f.a.x-g.a.x, f.a.y-g.a.y) > .08;
      if (jump || (busy && Math.hypot(f.a.x-g.a.x, f.a.y-g.a.y) > .006)){
        const p=ln._pend;
        if (p && Math.abs(f.th-p.th)<.05 && Math.hypot(f.a.x-p.a.x, f.a.y-p.a.y)<.025 && Math.hypot(f.b.x-p.b.x, f.b.y-p.b.y)<.025){ if (++p.n<4){ locked++; continue; } k=1; }
        else { ln._pend={...f, n:1}; locked++; continue; }
      }
    }
    ln._pend=null; ln._tape=r;
    if (Math.hypot(f.a.x-cur.a.x, f.a.y-cur.a.y) > .01) delete LW.base[ln.id];
    ln._a={x:cur.a.x+(f.a.x-cur.a.x)*k, y:cur.a.y+(f.a.y-cur.a.y)*k}; ln._b={x:cur.b.x+(f.b.x-cur.b.x)*k, y:cur.b.y+(f.b.y-cur.b.y)*k};
    locked++;
  }
  LW.lock = S.lines.length ? locked>0 : null;
  const ln0=S.lines[0], at=BGM.at;
  if (!force && ln0 && ln0._a && at && BGM.ready && SRC===video && !(Hold.on || Zone.viol || Judge.viol)){
    const L=lineOf(ln0), mv=Math.max(Math.hypot(L.a.x-at.a.x, L.a.y-at.a.y), Math.hypot(L.b.x-at.b.x, L.b.y-at.b.y));
    if (mv>.02 && !ln0._pend){ bgCapture(video); Zone.st={}; Zone.occ={}; LW.base={}; tracks=[]; logEv('📷 Camera moved – the line followed the tape and the empty road was re-learned', 'var(--blue)'); }
  }
}
/* line watcher: notices when something covers the stop line (works even if the AI loses the box for a moment) */
const LW = { c:document.createElement('canvas'), base:{}, run:{} };
function lineWatch(t){
  if (!S.lines.length) return;
  const W=192, H=Math.round(W*VH()/VW()), c=LW.c; c.width=W; c.height=H; const x=c.getContext('2d',{willReadFrequently:true}); x.drawImage(SRC,0,0,W,H);
  const img=x.getImageData(0,0,W,H).data, NS=48;
  for (const ln of S.lines){
    const L=lineOf(ln), cur=new Float32Array(NS*3);
    for (let i=0;i<NS;i++){ const f=(i+.5)/NS, X=clamp(Math.round((L.a.x+(L.b.x-L.a.x)*f)*W),0,W-1), Y=clamp(Math.round((L.a.y+(L.b.y-L.a.y)*f)*H),0,H-1), k=(Y*W+X)*4; cur[i*3]=img[k]; cur[i*3+1]=img[k+1]; cur[i*3+2]=img[k+2]; }
    const base=LW.base[ln.id]; if (!base){ LW.base[ln.id]=cur; LW.run[ln.id]=0; continue; }
    let changed=0; for (let i=0;i<NS;i++){ const d=Math.abs(cur[i*3]-base[i*3])+Math.abs(cur[i*3+1]-base[i*3+1])+Math.abs(cur[i*3+2]-base[i*3+2]);
      if (d>70) changed++; else for (let j=0;j<3;j++) base[i*3+j]+= (cur[i*3+j]-base[i*3+j])*.05; }
    const occ = changed/NS > .12; LW.run[ln.id] = occ ? (LW.run[ln.id]||0)+1 : 0;
    if (LW.run[ln.id]===3){   // covered for 3 frames in a row → find the vehicle that is there
      const VWp=VW(), VHp=VH(); let near=null, nd=VHp*.25;
      for (const tr of tracks){ if (tr.missed>30) continue; const ax=L.a.x*VWp, ay=L.a.y*VHp, bx=L.b.x*VWp, by=L.b.y*VHp, len=Math.hypot(bx-ax,by-ay)||1;
        const dd=Math.abs(((bx-ax)*(tr.cy-ay)-(by-ay)*(tr.cx-ax))/len); if (dd<nd){ nd=dd; near=tr; } }
      if (near && !near.crossT[ln.id]){ near.crossT[ln.id]=t; onCross(near, ln, t, near.side[ln.id] || sideOf(near, ln, true)); }
    }
  }
}

const LineEd = { active:false, pts:[], snap:null };
function openFreeze(drawFn, w, h){
  freeze.width=w; freeze.height=h; LineEd.snap = document.createElement('canvas'); LineEd.snap.width=w; LineEd.snap.height=h;
  drawFn(LineEd.snap.getContext('2d')); LineEd.pts=[]; LineEd.active=true;
  freeze.classList.remove('hide'); setStageAR(w, h);
  const r = findTape(LineEd.snap, w, h, null);
  if (r){ LineEd.pts=[r.a, r.b]; toast('✨ Suggested a line on the tape – drag its ends to adjust, or drag on the photo to draw your own', 'ok'); }
  else toast('Drag on the photo to draw the stop line along your tape');
  drawFreeze(); camUI();
}
function closeFreeze(){ $('#st-line')?.classList.remove('editing'); LineEd.active=false; LineEd.pts=[]; freeze.classList.add('hide'); $('#linehelp').classList.add('hide'); $('#saveLineBtn').disabled=true; if (Cam.on) setStageAR(VW(), VH()); camUI(); }
function drawFreeze(){
  const w=freeze.width, h=freeze.height; fctx.drawImage(LineEd.snap,0,0);
  fctx.fillStyle='rgba(26,35,64,.15)'; fctx.fillRect(0,0,w,h);
  const P = LineEd.pts.map(p=>({x:p.x*w, y:p.y*h})), sc = w/640;
  if (P.length===2) drawLine(fctx, P[0], P[1], '#3D6BFF', $('#lineName').value||'Line', sc, true);
  P.forEach((p,i)=>{ fctx.beginPath(); fctx.arc(p.x,p.y,15*sc,0,7); fctx.fillStyle='rgba(61,107,255,.18)'; fctx.fill(); fctx.beginPath(); fctx.arc(p.x,p.y,11*sc,0,7); fctx.fillStyle='#fff'; fctx.fill(); fctx.lineWidth=4*sc; fctx.strokeStyle='#3D6BFF'; fctx.stroke(); fctx.fillStyle='#1A2340'; fctx.font=`700 ${12*sc}px Plus Jakarta Sans`; fctx.textAlign='center'; fctx.textBaseline='middle'; fctx.fillText(i+1,p.x,p.y+1); });
  $('#st-line')?.classList.toggle('editing', LineEd.active);
  const lh=$('#linehelp'); lh.classList.toggle('hide', !LineEd.active);
  lh.textContent = LineEd.pts.length===0 ? 'Drag along the tape to draw the line' : LineEd.pts.length===1 ? 'Now tap the other end' : 'Drag the ends or the line to adjust · then press “Save line”';
  $('#saveLineBtn').disabled = LineEd.pts.length<2;
}
/* drawing the line: drag on the photo to draw it · drag a round end to move that end · drag the line to move all of it
   (or tap one end, then the other). Nothing is snapped unless you press "Snap to tape". */
const LDrag = { mode:null, i:-1, start:null, orig:null, moved:false };
function freezePt(e){ const r=freeze.getBoundingClientRect(); return {x:clamp((e.clientX-r.left)/r.width,0,1), y:clamp((e.clientY-r.top)/r.height,0,1), px:r.width, py:r.height}; }
freeze.addEventListener('pointerdown', e => {
  if (!LineEd.active) return; e.preventDefault();
  const p=freezePt(e), P=LineEd.pts, near=(q)=>Math.hypot((q.x-p.x)*p.px, (q.y-p.y)*p.py);
  freeze.setPointerCapture?.(e.pointerId);
  Object.assign(LDrag, {start:p, moved:false, orig:P.map(q=>({...q}))});
  const end = P.findIndex(q=>near(q) < 28);
  if (end>=0){ LDrag.mode='end'; LDrag.i=end; return; }
  if (P.length===2){   // close to the line itself → move the whole line
    const A=p.px/p.py, dx=(P[1].x-P[0].x)*A, dy=P[1].y-P[0].y, l2=dx*dx+dy*dy||1, t=clamp(((p.x-P[0].x)*A*dx+(p.y-P[0].y)*dy)/l2,0,1);
    const cx=P[0].x+(P[1].x-P[0].x)*t, cy=P[0].y+(P[1].y-P[0].y)*t;
    if (Math.hypot((cx-p.x)*p.px,(cy-p.y)*p.py) < 18){ LDrag.mode='move'; return; }
  }
  if (P.length===1){ LineEd.pts=[P[0], {x:p.x,y:p.y}]; LDrag.mode='end'; LDrag.i=1; drawFreeze(); return; }   // second tap
  LineEd.pts=[{x:p.x,y:p.y}, {x:p.x,y:p.y}]; LDrag.mode='draw'; LDrag.i=1; drawFreeze();                      // start a new line
});
freeze.addEventListener('pointermove', e => {
  if (!LineEd.active || !LDrag.mode) return;
  const p=freezePt(e); if (Math.hypot((p.x-LDrag.start.x)*p.px,(p.y-LDrag.start.y)*p.py) > 4) LDrag.moved=true;
  if (LDrag.mode==='move'){ const dx=p.x-LDrag.start.x, dy=p.y-LDrag.start.y; LineEd.pts=LDrag.orig.map(q=>({x:clamp(q.x+dx,0,1), y:clamp(q.y+dy,0,1)})); }
  else LineEd.pts[LDrag.i]={x:p.x, y:p.y};
  drawFreeze();
});
const endLineDrag = () => {
  if (!LDrag.mode) return;
  if (LDrag.mode==='draw' && !LDrag.moved) LineEd.pts=[LineEd.pts[0]];   // just a tap: wait for the other end
  LDrag.mode=null; drawFreeze();
};
freeze.addEventListener('pointerup', endLineDrag); freeze.addEventListener('pointercancel', endLineDrag);
$('#lineName').addEventListener('input', ()=>LineEd.active && drawFreeze());
$('#roadUp').addEventListener('change', async e => { const f=e.target.files[0]; e.target.value=''; if(!f) return; const img=await fileToImg(f); const w=Cam.on?VW():img.naturalWidth, h=Cam.on?VH():img.naturalHeight; openFreeze(c=>c.drawImage(img,0,0,w,h), w, h); });
/* look at the pixels under the drawn line (and beside it) to learn what the tape looks like */
function learnTape(c, a, b){
  const w=c.width, h=c.height, d=c.getContext('2d',{willReadFrequently:true}).getImageData(0,0,w,h).data;
  const at=(x,y)=>{ x=clamp(Math.round(x),0,w-1); y=clamp(Math.round(y),0,h-1); const k=(y*w+x)*4; return [d[k],d[k+1],d[k+2]]; };
  const ax=a.x*w, ay=a.y*h, bx=b.x*w, by=b.y*h, len=Math.hypot(bx-ax,by-ay)||1, nx=-(by-ay)/len, ny=(bx-ax)/len, off=h*.07;
  const on=[], side=[];
  for (let i=1;i<40;i++){ const f=i/40, x=ax+(bx-ax)*f, y=ay+(by-ay)*f; on.push(at(x,y)); side.push(at(x+nx*off,y+ny*off), at(x-nx*off,y-ny*off)); }
  const med=arr=>[0,1,2].map(j=>arr.map(p=>p[j]).sort((p,q)=>p-q)[arr.length>>1]);
  const [r,g,bb]=med(on), [r0,g0,b0]=med(side), mx=Math.max(r,g,bb), sat=mx?(mx-Math.min(r,g,bb))/mx:0, lum=r*.3+g*.59+bb*.11, lum0=r0*.3+g0*.59+b0*.11;
  if (sat>.28 && mx>50) return {pol:'color', col:{h:rgbHue(r,g,bb), s:sat}};   // a coloured tape
  return {pol: lum<lum0 ? 'dark' : 'light'};                                   // a black / grey or white tape
}
function saveLine(){
  if (LineEd.pts.length<2) return;
  const t=document.createElement('canvas'); t.width=192; t.height=Math.round(192*freeze.height/freeze.width); t.getContext('2d').drawImage(freeze,0,0,t.width,t.height);
  const ln = {id:uid(), name:($('#lineName').value||'Stop line').trim(), a:LineEd.pts[0], b:LineEd.pts[1], thumb:t.toDataURL('image/jpeg',.75)};
  // remember where the line sits on the tape, so it can follow the tape when the camera moves
  const A=freeze.width/freeze.height, look=learnTape(LineEd.snap, ln.a, ln.b); ln.pol=look.pol; if (look.col) ln.col=look.col;
  const tape=findTape(LineEd.snap, freeze.width, freeze.height, {a:ln.a, b:ln.b}, ln.pol, ln.col);
  if (tape && perpTo(ln, tape, A) < .15){ ln.rel={a:relTo(tape, ln.a, A), b:relTo(tape, ln.b, A)}; ln.tapeRef={a:tape.a, b:tape.b}; }
  S.lines.push(ln); DB.put('lines', ln); closeFreeze(); renderLines(); renderCounts();
  toast(`“${esc(ln.name)}” saved on the ${tapeName(ln)} tape${ln.rel?'':' (it stays exactly where you drew it)'} – Live mode watches this line 🛣️`, 'ok');
}
function renderLines(){
  $('#lineList').innerHTML = S.lines.length ? S.lines.map(l=>`<div class="lineitem"><img src="${l.thumb}" alt=""><div class="grow"><b>${esc(l.name)}</b><div class="hint">${l.pol?`<b>${tapeName(l)}</b> tape${l.rel?' · follows the tape':' · fixed where drawn'} · `:''}Watching for vehicles crossing</div></div><button class="btn sm danger" data-act="delLine" data-id="${l.id}">${icon('i-trash')}Delete</button></div>`).join('')
    : `<div class="emptyhint">No lines yet. Take a road photo and drag along your tape.</div>`;
}

/* =====================================================================
   MICROPHONE – dB meter + sound fingerprint
   ===================================================================== */
const NB = 32, FRAMES = 20; // 32 frequency bands, 20 frames × 50 ms = 1 second
const Mic = { on:false, ctx:null, an:null, stream:null, td:null, fd:null, edges:[], frames:[], db:0, dbS:0, hist:[], rec:null, iv:null, tick:0, heard:null, probs:{} };
async function micStart(){
  try{
    Mic.stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false, noiseSuppression:false, autoGainControl:false}});
    Mic.ctx = new (window.AudioContext||window.webkitAudioContext)(); await Mic.ctx.resume();
    const src = Mic.ctx.createMediaStreamSource(Mic.stream); Mic.an = Mic.ctx.createAnalyser(); Mic.an.fftSize=2048; Mic.an.smoothingTimeConstant=0; src.connect(Mic.an);
    Mic.td = new Float32Array(Mic.an.fftSize); Mic.fd = new Float32Array(Mic.an.frequencyBinCount);
    const hz = Mic.ctx.sampleRate/Mic.an.fftSize; Mic.edges=[];
    for (let i=0;i<=NB;i++) Mic.edges.push(Math.max(1, Math.round(80*Math.pow(8000/80, i/NB)/hz)));
    Mic.on=true; Mic.iv=setInterval(micTick, 50); micUI();
  } catch(e){ console.error(e); toast('Microphone blocked or not found. Allow mic access in the browser.', 'bad'); }
}
function micStop(){ clearInterval(Mic.iv); Mic.stream?.getTracks().forEach(t=>t.stop()); Mic.ctx?.close(); Object.assign(Mic,{on:false,stream:null,ctx:null,frames:[],rec:null,heard:null}); micUI(); }
function micUI(){
  $$('[data-act="mic"]').forEach(b => { b.classList.toggle('on', Mic.on); b.classList.toggle('lilac', !Mic.on); b.querySelector('span').textContent = Mic.on ? 'Turn mic off' : 'Turn mic on'; });
  if (!Mic.on){ $$('.dbv').forEach(e=>e.textContent='--'); $$('.meter .fill').forEach(e=>e.style.width='0'); $$('.heardTxt').forEach(e=>e.textContent='—'); }
}
function micTick(){
  const an=Mic.an; an.getFloatTimeDomainData(Mic.td);
  let s=0; for (const x of Mic.td) s+=x*x; const rms=Math.sqrt(s/Mic.td.length);
  Mic.db = clamp(20*Math.log10(rms+1e-9) + S.settings.sound.calib, 0, 130);
  Mic.dbS = Mic.dbS*.6 + Mic.db*.4;
  Mic.hist.push(Mic.db); if (Mic.hist.length>160) Mic.hist.shift();
  an.getFloatFrequencyData(Mic.fd);
  const fr = new Float32Array(NB);
  for (let b=0;b<NB;b++){ let p=0, n=0; for (let i=Mic.edges[b]; i<Math.max(Mic.edges[b]+1, Mic.edges[b+1]) && i<Mic.fd.length; i++){ p+=Math.pow(10, Mic.fd[i]/10); n++; } fr[b]=Math.log10(p/(n||1)+1e-12); }
  fr.db = Mic.db;
  Mic.frames.push(fr); if (Mic.frames.length>40) Mic.frames.shift();
  if (Mic.rec){ Mic.rec.frames.push(fr); if (Mic.rec.frames.length>=FRAMES){ const r=Mic.rec; Mic.rec=null; r.done(soundFeature(r.frames)); } }
  if (++Mic.tick % 5 === 0) liveSound();
  checkLoud();
  drawMic();
}
function soundFeature(frames){
  const m=new Float32Array(NB), sd=new Float32Array(NB), n=frames.length;
  frames.forEach(f=>{ for(let b=0;b<NB;b++) m[b]+=f[b]/n; });
  frames.forEach(f=>{ for(let b=0;b<NB;b++) sd[b]+=(f[b]-m[b])**2/n; });
  let mm=0; for (let b=0;b<NB;b++){ sd[b]=Math.sqrt(sd[b]); mm+=m[b]/NB; }
  const v = new Float32Array(NB*2); for (let b=0;b<NB;b++){ v[b]=m[b]-mm; v[NB+b]=sd[b]*1.5; }
  return l2(v);
}
function liveSound(){
  const enough = Mic.frames.length>=FRAMES, last = Mic.frames.slice(-FRAMES);
  const loudest = last.reduce((a,f)=>Math.max(a,f.db||0),0);
  if (!enough || loudest < S.settings.sound.gate || !S.sSamples.length){ Mic.heard = loudest < S.settings.sound.gate ? {name:'Quiet', q:true} : null; Mic.probs={}; }
  else {
    const p = predict('s', soundFeature(last));
    if (p){ Mic.probs = p.probs||{}; const c = clsById('s', p.cls); Mic.heard = c && p.conf>=.5 ? {name:c.name, conf:p.conf, id:c.id} : {name:'Not sure', q:true};
      if (Mic.heard.id) fire('sound', {label:Mic.heard.id, name:Mic.heard.name}); }
  }
  $$('.heardTxt').forEach(e=>e.textContent = Mic.heard ? Mic.heard.name + (Mic.heard.conf ? ` · ${Math.round(Mic.heard.conf*100)}%` : '') : '—');
  $('#sbars').innerHTML = S.sClasses.map(c => { const v = Mic.probs[c.id]||0; return `<div class="br" style="--c:${c.color}"><span>${esc(c.name)}</span><i><b style="width:${v*100}%"></b></i><span class="num">${Math.round(v*100)}%</span></div>`; }).join('');
}
function loudLimit(){ const r = S.rules.find(r=>r.on && r.trigger==='loud'); return r ? +r.db : null; }
function drawMic(){
  if (document.hidden) return;   // no need to paint the meter in a background tab
  const lim = loudLimit();
  $$('.dbv').forEach(e=>e.textContent=Math.round(Mic.dbS));
  $$('.meter').forEach(m=>{ m.querySelector('.fill').style.width = clamp((Mic.dbS-20)/100*100,0,100)+'%'; const l=m.querySelector('.lim'); l.style.display = lim?'block':'none'; if (lim) l.style.left = clamp((lim-20)/100*100,0,100)+'%'; });
  if (S.mode!=='live') return;
  const c=$('#spark'), x=c.getContext('2d'), w=c.width, h=c.height; x.clearRect(0,0,w,h);
  const yOf = d => h - clamp((d-20)/100,0,1)*h;
  if (lim){ x.strokeStyle='#F04A5A'; x.setLineDash([6,6]); x.lineWidth=2; x.beginPath(); x.moveTo(0,yOf(lim)); x.lineTo(w,yOf(lim)); x.stroke(); x.setLineDash([]); x.fillStyle='#C42F3C'; x.font='600 20px Plus Jakarta Sans'; x.fillText(`limit ${lim} dB`, 8, yOf(lim)-6); }
  const g=x.createLinearGradient(0,0,0,h); g.addColorStop(0,'rgba(139,108,255,.55)'); g.addColorStop(1,'rgba(139,108,255,0)');
  x.beginPath(); x.moveTo(0,h); Mic.hist.forEach((d,i)=>x.lineTo(i/(159)*w, yOf(d))); x.lineTo((Mic.hist.length-1)/159*w,h); x.closePath(); x.fillStyle=g; x.fill();
  x.beginPath(); Mic.hist.forEach((d,i)=> i? x.lineTo(i/159*w,yOf(d)) : x.moveTo(0,yOf(d))); x.strokeStyle='#6447E0'; x.lineWidth=3; x.stroke();
}
function recordSound(clsId, n=1){
  if (!Mic.on){ toast('Turn the mic on first 🎤'); return; }
  const btns = $$(`[data-rec="${clsId}"]`); btns.forEach(b=>{ b.disabled=true; b.dataset.old=b.innerHTML; b.innerHTML='<span class="recring"></span>Listening…'; });
  let left=n;
  const one = () => { Mic.rec = {frames:[], done:vec => {
    const s={id:uid(), cls:clsId, vec}; S.sSamples.push(s); DB.put('sounds', s); Brain.s.stale=true; renderS(); renderCounts();
    if (--left>0) setTimeout(one, 120); else { $$(`[data-rec="${clsId}"]`).forEach(b=>{ b.disabled=false; }); toast('Sound saved ✔','ok'); }
  }}; };
  one();
}
function renderS(){
  const el=$('#sList');
  if (!S.sClasses.length){ el.innerHTML = `<div class="emptyhint">No sounds yet. Add <b>Background</b> first, then <b>Horn</b>, <b>Siren</b>… 🔊</div>`; return; }
  el.innerHTML = S.sClasses.map(c => { const n = S.sSamples.filter(s=>s.cls===c.id).length;
    return `<div class="cls" style="--c:${c.color}"><div class="cls-h"><span class="dot"></span><b>${esc(c.name)}</b><span class="cnt">${n} clip${n===1?'':'s'}</span><button class="x" data-act="delS" data-id="${c.id}" title="Delete this sound">${icon('i-trash')}</button></div>
      <div class="dots">${Array.from({length:Math.min(n,40)},(_,i)=>`<i style="animation-delay:${Math.min(i,10)*20}ms"></i>`).join('')}${n>40?`<span class="hint">+${n-40}</span>`:''}${!n?'<span class="hint">No clips yet</span>':''}</div>
      <div class="cls-a"><button class="btn sm lilac" data-rec="${c.id}" data-n="1">${icon('i-mic')}Record 1 s</button><button class="btn sm" data-rec="${c.id}" data-n="5">${icon('i-mic')}Record 5 clips</button>${n?`<button class="btn sm" data-act="undoS" data-id="${c.id}">Undo last</button>`:''}</div></div>`; }).join('');
}

/* =====================================================================
   SIGNAL – simulator (when no ESP32) + status from ESP32
   Commands (same text goes to the ESP32 over BLE):
     CFG,green,yellow,red,max   SRV,i,open,close,mode(0 main/1 reverse)
     ADD,R|G,sec   GO,R|Y|G   RUN,0|1   TST,i,angle   SAVE   HELLO
   Status back:  S,<R|Y|G>,<seconds left>,<paused 0|1>
   ===================================================================== */
const Sig = { state:'G', remain:0, paused:false, total:1, prevState:null, sleep:false };
const Sim = {
  phase:'G', start:0, end:0, paused:false, left:0, iv:null, sleep:false, sleepLeft:0,
  dur(p){ const T=S.settings.timing; return 1000*(p==='G'?T.green:p==='Y'?T.yellow:T.red); },
  holdUntil:0,
  enter(p){ this.holdUntil=0; this.phase=p; this.start=Date.now(); this.end=this.start+this.dur(p); if (this.paused) this.left=this.dur(p); },
  begin(){ if(!this.start) this.enter('G'); clearInterval(this.iv); this.iv=setInterval(()=>this.tick(), 200); this.tick(); },
  stop(){ clearInterval(this.iv); this.iv=null; },
  tick(){ const now=Date.now();
    if (this.sleep){ onStatus(`S,${this.phase},${Math.ceil(this.sleepLeft/1000)},${this.paused?1:0},1`); return; }
    const holding = this.phase==='R' && now<this.holdUntil;
    if (holding && !this.paused && this.end-now<1000) this.end=now+1000;   // red never ends while a jumper is past the line
    if (!this.paused && now>=this.end) this.enter(this.phase==='G'?'Y':this.phase==='Y'?'R':'G');
    const rem = Math.ceil((this.paused?this.left:this.end-now)/1000); onStatus(`S,${this.phase},${Math.max(0,rem)},${this.paused?1:0},0`); },
  handle(cmd){ const p=cmd.split(','), now=Date.now();
    if (p[0]==='ADD' && p[1]===this.phase){ const ms=(+p[2])*1000, cap=this.start+S.settings.timing.maxPhase*1000;
      if (this.paused) this.left+=ms; else this.end=Math.max(this.end, Math.min(this.end+ms, cap)); }
    else if (p[0]==='GO') this.enter(p[1]);
    else if (p[0]==='SLEEP'){ if (p[1]==='1' && !this.sleep){ this.sleep=true; this.sleepLeft=this.paused?this.left:Math.max(0,this.end-now); this.holdUntil=0; }
      else if (p[1]==='0' && this.sleep){ this.sleep=false; if (this.paused) this.left=this.sleepLeft; else this.end=now+this.sleepLeft; } }
    else if (this.sleep) { /* switched off: ignore everything else */ }
    else if (p[0]==='REL' && this.phase==='R'){ this.holdUntil=0; const cap=S.settings.timing.maxPhase*1000; if (this.paused) this.left=Math.min(this.left,cap); else if (this.end-now>cap) this.end=now+cap; }
    else if (p[0]==='HOLD' && this.phase==='R'){ this.holdUntil=now+2500; const ms=(+p[1]||0)*1000; if (this.paused) this.left+=ms; else this.end+=ms; }
    else if (p[0]==='RUN'){ if (p[1]==='0' && !this.paused){ this.paused=true; this.left=this.end-now; } else if (p[1]==='1' && this.paused){ this.paused=false; this.end=now+this.left; } }
    if (this.iv) this.tick(); }
};
function send(cmd){ if (BLE.connected) BLE.write(cmd); else Sim.handle(cmd); }

function onStatus(str){
  const p = String(str).trim().split(','); if (p[0]!=='S') return;
  const st=p[1], rem=+p[2]||0;
  if (st!==Sig.state || rem>Sig.total){ Sig.total=Math.max(rem,1); }
  if (st!==Sig.state){ if (st!=='R'){ tracks.forEach(tr=>tr.viol=null); Hold.on=false; Judge.viol=false; Judge.jumped=false; Zone.viol=false; } Sig.prevState=Sig.state; Sig.state=st; logEv(st==='R'?'🔴 Light turned RED – gate 1 closes':st==='G'?'🟢 Light turned GREEN – gate 1 opens':'🟡 Light turned YELLOW', st==='R'?'var(--red)':st==='G'?'var(--green)':'var(--sun)', true); }
  const changed = rem!==Sig.remain; Sig.remain=rem; Sig.paused=p[3]==='1'; Sig.sleep=p[4]==='1';
  renderSignal(changed);
}
function renderSignal(bump){
  const st=Sig.state, off=Sig.sleep;
  $('#lampR').classList.toggle('on', !off && st==='R'); $('#lampY').classList.toggle('on', !off && st==='Y'); $('#lampG').classList.toggle('on', !off && st==='G');
  const col = st==='R'?'#FF4D55':st==='Y'?'#FFC53A':'#2DE08A', pc = st==='R'?'var(--red)':st==='Y'?'var(--sun-d)':'var(--green)';
  const txt = off ? '    ' : String(Sig.remain).padStart(4,' ').slice(-4);
  $$('#seg span').forEach((s,i)=>{ const ch = txt[i]===' ' ? '' : txt[i]; if (s.textContent!==ch){ s.textContent=ch; if (bump){ s.classList.remove('bump'); void s.offsetWidth; s.classList.add('bump'); } } });
  $('#seg').style.setProperty('--segc', col);
  const ph=$('#phase'); ph.textContent = off ? 'SIGNAL OFF' : Sig.paused ? 'PAUSED' : st==='R'?'STOP':st==='Y'?'GET READY':'GO'; ph.style.setProperty('--pc', off?'var(--muted)':pc);
  $('#sigOffNote').classList.toggle('hidden', !off);
  const bar=$('#phasebar'); bar.style.width = off ? '0' : (Sig.remain/Sig.total*100)+'%'; bar.style.setProperty('--pc', pc); bar.parentElement.style.setProperty('--pc', pc);
  const pb=$('#pauseBtn'); pb.querySelector('span').textContent = Sig.paused?'Resume signal':'Pause signal'; pb.querySelector('use').setAttribute('href', Sig.paused?'#i-play':'#i-pause');
  renderGates(); renderHud(); updateRuleHits();
}
function gateOpen(i){ if (Sig.sleep) return false; const mainOpen = Sig.state!=='R'; const m = i===0 ? 'main' : S.settings.servos[i].mode; return m==='main' ? mainOpen : !mainOpen; }
let gateKey='';
function renderGates(force){
  const key = Sig.state + Sig.sleep + JSON.stringify(S.settings.servos); if (!force && key===gateKey) return; gateKey=key;
  $('#gates').innerHTML = S.settings.servos.map((s,i)=>{ const o=gateOpen(i); return `<div class="gate ${o?'open':'closed'}"><div class="gatepic"><div class="base"></div><div class="post"></div><div class="arm"></div></div><b>${esc(s.name)}</b><span>${o?'OPEN':'CLOSED'} · ${o?s.open:s.close}°</span></div>`; }).join('');
}
function renderHud(){
  const st=Sig.state, c = st==='R'?'var(--red)':st==='Y'?'var(--sun)':'var(--green)';
  $('#hud').innerHTML = (S.mode==='live' && (Cam.on || Photo.on)) ? `<span class="hp" style="--c:${c}"><i></i>${st==='R'?'RED':st==='Y'?'YELLOW':'GREEN'} · ${Sig.remain}s</span>${Mic.on?`<span class="hp" style="--c:var(--lilac)"><i></i>${Math.round(Mic.dbS)} dB</span>`:''}${Hold.on?`<span class="hp" style="--c:var(--red)"><i></i>Holding RED · gate closed</span>`:''}${Judge.state && judgeActive()?(()=>{ const c=JCLASSES.find(k=>k.id===Judge.state); return c ? `<span class="hp" style="--c:${c.color}"><i></i>Line AI: ${c.name} · ${Math.round(Judge.conf*100)}%</span>` : `<span class="hp" style="--c:var(--sun)"><i></i>Line AI: not sure</span>`; })():''}${zoneOn()&&Cal.state==='locked'&&S.lines[0]&&!S.lines[0].behind?`<span class="hp" style="--c:var(--sun)"><i></i>Drive a car over the line once to learn the direction</span>`:''}${Cal.state==='locked'?`<span class="hp" style="--c:var(--blue)"><i></i>🔒 Line locked · watching vehicles</span>`:Cal.state==='search'?`<span class="hp" style="--c:var(--sun)"><i></i>Camera moved – finding the line…</span>`:Cal.state==='calib'?`<span class="hp" style="--c:var(--sun)"><i></i>Calibrating…</span>`:''}` : '';
}

/* =====================================================================
   BLUETOOTH LE – ESP32
   ===================================================================== */
const BLE = {
  dev:null, cmd:null, stat:null, connected:false, q:Promise.resolve(),
  async connect(){
    if (!navigator.bluetooth){ toast('Web Bluetooth needs Google Chrome or Microsoft Edge (desktop or Android).', 'bad'); return; }
    try{
      setChip('busy','Connecting…');
      this.dev = await navigator.bluetooth.requestDevice({filters:[{services:[BLE_SVC]},{namePrefix:'SignalSense'}], optionalServices:[BLE_SVC]});
      this.dev.addEventListener('gattserverdisconnected', ()=>this.onDisc());
      const server = await this.dev.gatt.connect(), svc = await server.getPrimaryService(BLE_SVC);
      this.cmd = await svc.getCharacteristic(BLE_CMD); this.stat = await svc.getCharacteristic(BLE_STAT);
      await this.stat.startNotifications();
      this.stat.addEventListener('characteristicvaluechanged', e => onStatus(new TextDecoder().decode(e.target.value)));
      this.connected = true; Sim.stop(); setChip('on', this.dev.name||'ESP32 connected');
      $('#sigSrc').textContent='ESP32'; $('#sigSrc').className='badge ok';
      pushConfig(false); this.write('HELLO');
      toast('ESP32 connected over Bluetooth 🎉', 'ok'); logEv('🔗 ESP32 connected', 'var(--blue)');
    } catch(e){ console.warn(e); setChip('off'); if (e.name!=='NotFoundError') toast('Could not connect: '+e.message, 'bad'); }
  },
  write(s){ this.q = this.q.then(async()=>{ if (!this.connected || !this.cmd) return; try{ const d=new TextEncoder().encode(s); if (this.cmd.writeValueWithResponse) await this.cmd.writeValueWithResponse(d); else await this.cmd.writeValue(d); await sleep(20); } catch(e){ console.warn('BLE write', s, e); } }); return this.q; },
  disconnect(){ try{ this.dev?.gatt?.disconnect(); }catch(e){} },
  onDisc(){
    if (!this.connected) return; this.connected=false; setChip('off');
    $('#sigSrc').textContent='Simulator'; $('#sigSrc').className='badge';
    Sim.phase=Sig.state; Sim.start=Date.now(); Sim.end=Date.now()+Sig.remain*1000; Sim.paused=Sig.paused; Sim.left=Sig.remain*1000; Sim.begin();
    toast('ESP32 disconnected – using the on-screen simulator.', 'warn'); logEv('⚠️ ESP32 disconnected', 'var(--sun)');
  }
};
function setChip(s, txt){ const c=$('#bleBtn'); c.dataset.s=s; $('#bleTxt').textContent = txt || (s==='on'?'Connected':'Connect ESP32'); }
function pushConfig(save){
  const T=S.settings.timing; send(`CFG,${T.green},${T.yellow},${T.red},${T.maxPhase}`);
  S.settings.servos.forEach((s,i)=>send(`SRV,${i},${s.open},${s.close},${i===0||s.mode==='main'?0:1}`));
  if (save) send('SAVE');
  send(Cam.on || Photo.on || !camFeat() ? 'SLEEP,0' : 'SLEEP,1');
}

/* =====================================================================
   LIVE · tracking, line crossing, rules
   ===================================================================== */
let tracks=[], trackSeq=0, trainDets=[], lastDetT=0;
const Stats = {now:0, cross:0, viol:0, honk:0, add:0};
function setStat(k, v){ Stats[k]=v; const el=$('#st'+k[0].toUpperCase()+k.slice(1)); const t = k==='add' ? v+'s' : String(v); if (el.textContent!==t){ el.textContent=t; el.classList.remove('bump'); void el.offsetWidth; el.classList.add('bump'); } }

function updateTracks(dets, t){
  const W=VW(), H=VH(), D=S.settings.det;
  tracks.forEach(tr=>tr.matched=false);
  for (const d of dets.slice(0, D.maxBoxes)){
    const cx=d.x+d.w/2, cy=d.y+d.h/2; let best=null, bd=1e9;
    // a car the AI lost for a moment (e.g. on the dark tape) may be found again a bit further away
    for (const tr of tracks){ if (tr.matched) continue; const dd=Math.hypot(tr.cx-cx, tr.cy-cy), lim=Math.max(W,H)*(tr.missed>0?.32:.2); if (dd<lim && dd<bd){ bd=dd; best=tr; } }
    const wasLost = best ? best.missed>0 : false;
    if (!best){ best={id:++trackSeq, side:{}, crossT:{}, label:null, conf:0, lastCls:-1e9, seen:0, flash:0}; tracks.push(best); }
    else if (!wasLost && bd > Math.max(W,H)*.12) best.side={};   // jumped too far in one frame: probably a different object
    Object.assign(best, {x:d.x, y:d.y, w:d.w, h:d.h, cx, cy, cat:d.cat, score:d.score, matched:true, missed:0, ai:!d.blob}); best.seen++;
    // ask the vehicle brain what this box is (twice a second per vehicle)
    if (MP.ready && S.vSamples.length && t-best.lastCls>500){
      best.lastCls=t;
      const p = predict('v', embedCanvas(cropTo(SRC, d)));
      // Neural network: trust its probability, be a bit more relaxed on "looks like a photo I saw" (helps unseen toys)
      const nn = algoOf('v')==='nn' && Brain.v.mlp;
      if (p && p.conf >= (nn?.6:.5) && p.sim >= D.simThresh/100 - (nn?.12:0)){ best.label=p.cls; best.conf=p.conf; const c=clsById('v',p.cls); if (c) fire('vehicle', {label:c.id, name:c.name, track:best}); }
      else { best.label=null; best.conf=0; }
    }
    // line crossing test using the bottom-centre of the box (where wheels touch the road)
    // a small "dead zone" around the line stops wobbling boxes from counting as crossings
    const px=cx, py=cy, margin=H*.03;   // centre of the vehicle
    for (const ln0 of S.lines){
      const ln=ln0, L=lineOf(ln), ax=L.a.x*W, ay=L.a.y*H, bx=L.b.x*W, by=L.b.y*H, L2=(bx-ax)**2+(by-ay)**2 || 1, len=Math.sqrt(L2);
      const dist=((bx-ax)*(py-ay)-(by-ay)*(px-ax))/len, tp=((px-ax)*(bx-ax)+(py-ay)*(by-ay))/L2, prev=best.side[ln.id];
      const side = dist>margin ? 1 : dist<-margin ? -1 : 0;
      if (side!==0 && tp>-.05 && tp<1.05){
        if (prev && prev!==side && best.seen>2 && !best.crossT[ln.id]){ best.crossT[ln.id]=t; onCross(best, ln, t, prev); }
        best.side[ln.id]=side;
      }
    }
  }
  tracks = tracks.filter(tr=>{ if (!tr.matched) tr.missed=(tr.missed||0)+1; return tr.missed<40; });
  holdStep(t);
  const n = tracks.filter(tr=>tr.missed===0 && tr.seen>=3).length; if (n!==Stats.now) setStat('now', n);
  fire('count', {n});
}
function vehName(tr){ const c = tr.label && clsById('v', tr.label); return c ? c.name : 'Vehicle'; }
/* which side of the line is this vehicle on? (+1 / -1, or 0 = standing on the line) */
function sideOf(tr, ln, raw){
  const W=VW(), H=VH(), L=lineOf(ln), ax=L.a.x*W, ay=L.a.y*H, bx=L.b.x*W, by=L.b.y*H, len=Math.hypot(bx-ax,by-ay)||1;
  const d=((bx-ax)*(tr.cy-ay)-(by-ay)*(tr.cx-ax))/len; if (raw) return Math.sign(d)||1; return d>H*.03 ? 1 : d<-H*.03 ? -1 : 0;
}
/* "keep RED until the vehicle goes back": while a red-light jumper is still past the line,
   the light stays red (the gate stays shut) and seconds are added every second */
const Hold = { on:false, rule:null, last:0 };
function holdStep(t){
  let active=null;
  if (judgeActive() || zoneOn()) tracks.forEach(tr=>{ tr.viol=null; });   // the trained Line-jump AI decides – tracking can't keep the light held
  for (const tr of tracks){
    if (!tr.viol) continue; const ln=S.lines.find(l=>l.id===tr.viol.line); if (!ln){ tr.viol=null; continue; }
    const sd = sideOf(tr, ln);
    if (sd!==0 && sd===tr.viol.origin){ logEv(`↩️ ${esc(vehName(tr))} #${tr.id} went back behind “${esc(ln.name)}” – the red light can finish now`, 'var(--green)'); tr.viol=null; delete tr.crossT[ln.id]; continue; }
    if (!active) active=tr;
  }
  let r = active && S.rules.find(x=>x.id===active.viol.rule && x.on);
  if (!r && Judge.viol) r = S.rules.find(x=>x.id===Judge.rule && x.on);
  if (!r && Zone.viol) r = S.rules.find(x=>x.id===Zone.rule && x.on);
  if (r && Sig.state==='R' && !Sig.sleep){
    if (!Hold.on){ Hold.on=true; Hold.last=0; logEv(active ? `⛔ RED stays on and the gate stays closed until ${esc(vehName(active))} #${active.id} goes back` : '⛔ RED stays on and the gate stays closed until the vehicle goes back', 'var(--red)'); }
    Hold.rule=r.id;
    if (t-Hold.last>=1000){ Hold.last=t; send(`HOLD,${+r.sec||0}`); if (+r.sec) setStat('add', Stats.add+(+r.sec)); }
  } else if (Hold.on){
    Hold.on=false; Hold.rule=null;
    if (Sig.state==='R') send('REL');   // release: the red finishes, never longer than "Longest allowed"
    if (!active && !Judge.viol && !Zone.viol) logEv('✅ Road is clear behind the line – normal timing again', 'var(--green)');
  }
}
function onCross(tr, ln, t, origin){
  if (judgeActive() || zoneOn()) return;   // the Line-jump AI / zone watcher counts and decides instead (no double counting)   // the trained Line-jump AI counts and decides instead (no double counting)
  tr.flash=t; setStat('cross', Stats.cross+1);
  if (Sig.state==='R'){ setStat('viol', Stats.viol+1); const st=$('#stage'); st.classList.remove('viol'); void st.offsetWidth; st.classList.add('viol'); logEv(`🚨 ${esc(vehName(tr))} #${tr.id} crossed “${esc(ln.name)}” on RED!`, 'var(--red)'); }
  else logEv(`🚗 ${esc(vehName(tr))} #${tr.id} crossed “${esc(ln.name)}”`, 'var(--teal)');
  fire('cross', {line:ln.id, name:ln.name, track:tr, origin});
}
function checkLoud(){
  for (const r of S.rules) if (r.on && r.trigger==='loud' && Mic.db >= +r.db) { fire('loud', {db:Mic.db}); break; }
}

/* rules engine */
const TRIG = {cross:'a vehicle crosses', loud:'the sound is louder than', sound:'the AI hears', vehicle:'the AI sees', count:'vehicles on screen are at least'};
const ACT  = {holdRed:'keep RED until the vehicle goes back', addRed:'add seconds to RED', addGreen:'add seconds to GREEN', goRed:'switch to RED now', goGreen:'switch to GREEN now'};
const WHEN = {R:'RED', Y:'YELLOW', G:'GREEN', any:'any colour'};
function ruleMatches(r, trig, info){
  if (!r.on || r.trigger!==trig) return false;
  if (r.when!=='any' && r.when!==Sig.state) return false;
  if (trig==='cross') return r.line==='any' || r.line===info.line;
  if (trig==='loud') return info.db >= +r.db;
  if (trig==='sound' || trig==='vehicle') return r.label && r.label===info.label;
  if (trig==='count') return info.n >= +r.n;
  return false;
}
function fire(trig, info){
  if (S.mode!=='live') return;
  const now = performance.now();
  for (const r of S.rules){
    if (!ruleMatches(r, trig, info)) continue;
    if (now - (r._last||-1e9) < (+r.cool||3)*1000) continue;
    if ((r.action==='goGreen' && Sig.state==='G') || (r.action==='goRed' && Sig.state==='R')) continue;
    if (r.action==='holdRed'){   // only makes sense on red, for the vehicle that crossed
      if (trig!=='cross' || Sig.state!=='R' || !info.track) continue;
      info.track.viol = {line:info.line, origin:info.origin, rule:r.id}; r._last=now;
      toast(`Rule: ${esc(vehName(info.track))} crossed on RED → red stays on until it goes back`, 'bad'); continue;
    }
    r._last = now; doAction(r, trig, info);
  }
}
function doAction(r, trig, info){
  const nm = esc(info.name||''); const why = trig==='cross' ? `vehicle crossed “${nm}”` : trig==='loud' ? `honk ${Math.round(info.db)} dB (limit ${r.db})` : trig==='sound' ? `heard ${nm}` : trig==='vehicle' ? `saw ${nm}` : `${info.n} vehicles waiting`;
  if (trig==='loud') setStat('honk', Stats.honk+1);
  let what='';
  if (r.action==='addRed'){ send(`ADD,R,${r.sec}`); if (Sig.state==='R') setStat('add', Stats.add + (+r.sec)); what=`+${r.sec}s red`; }
  if (r.action==='addGreen'){ send(`ADD,G,${r.sec}`); what=`+${r.sec}s green`; }
  if (r.action==='goRed'){ send('GO,R'); what='switched to RED'; }
  if (r.action==='goGreen'){ send('GO,G'); what='switched to GREEN'; }
  logEv(`⚡ Rule: ${why} → <b>${what}</b>`, r.action.includes('Red')?'var(--red)':'var(--green)');
  toast(`Rule fired: ${why} → ${what}`, r.action.includes('Red')?'bad':'ok');
}

/* =====================================================================
   OVERLAY DRAWING
   ===================================================================== */
function rr(x, X, Y, w, h, r){ x.beginPath(); x.moveTo(X+r,Y); x.arcTo(X+w,Y,X+w,Y+h,r); x.arcTo(X+w,Y+h,X,Y+h,r); x.arcTo(X,Y+h,X,Y,r); x.arcTo(X,Y,X+w,Y,r); x.closePath(); }
function drawLine(x, a, b, color, name, sc, glow){
  x.save(); x.lineCap='round';
  if (glow){ x.shadowColor=color; x.shadowBlur=18*sc; }
  x.strokeStyle='#fff'; x.lineWidth=10*sc; x.beginPath(); x.moveTo(a.x,a.y); x.lineTo(b.x,b.y); x.stroke();
  x.shadowBlur=0; x.strokeStyle=color; x.lineWidth=6*sc; x.setLineDash([18*sc,10*sc]); x.lineDashOffset = -(performance.now()/30)%28*sc;
  x.beginPath(); x.moveTo(a.x,a.y); x.lineTo(b.x,b.y); x.stroke(); x.setLineDash([]);
  const mx=(a.x+b.x)/2, my=(a.y+b.y)/2; x.font=`700 ${13*sc}px Plus Jakarta Sans`; const tw=x.measureText(name).width;
  x.fillStyle=color; rr(x, mx-tw/2-10*sc, my-30*sc, tw+20*sc, 22*sc, 11*sc); x.fill();
  x.fillStyle='#fff'; x.textAlign='center'; x.textBaseline='middle'; x.fillText(name, mx, my-19*sc); x.restore();
}
/* the two strips of the zone watcher: blue = where vehicles wait, red = past the line (grey until the direction is known) */
function drawZones(x, ln, W, H, sc){
  const L=lineOf(ln), ax=L.a.x*W, ay=L.a.y*H, bx=L.b.x*W, by=L.b.y*H, len=Math.hypot(bx-ax,by-ay)||1, nx=-(by-ay)/len, ny=(bx-ax)/len;
  x.save();
  for (const s of [1,-1]){
    const g=ZONE.gap*H*s, wd=ZONE.width*H*s, occ=(Zone.st[ln.id]?.occ||{})[s];
    const role = !ln.behind ? null : s===ln.behind ? 'wait' : 'past';
    const col = role==='wait' ? '61,107,255' : role==='past' ? '240,74,90' : '139,149,178';
    x.beginPath(); x.moveTo(ax+nx*g, ay+ny*g); x.lineTo(bx+nx*g, by+ny*g); x.lineTo(bx+nx*wd, by+ny*wd); x.lineTo(ax+nx*wd, ay+ny*wd); x.closePath();
    x.fillStyle=`rgba(${col},${occ?.34:.10})`; x.fill(); x.setLineDash([6*sc,6*sc]); x.lineWidth=1.5*sc; x.strokeStyle=`rgba(${col},.7)`; x.stroke(); x.setLineDash([]);
    const tx=role==='wait'?'WAIT':role==='past'?'PAST LINE':'?', mx=(ax+bx)/2+nx*(g+wd)/2, my=(ay+by)/2+ny*(g+wd)/2;
    x.font=`800 ${12*sc}px Plus Jakarta Sans`; x.textAlign='center'; x.textBaseline='middle'; x.fillStyle=`rgba(${col},.95)`; x.fillText(tx, mx, my);
  }
  x.restore();
}
function drawBox(x, b, color, label, sc, alert){
  const {x:X, y:Y, w, h} = b, L = Math.min(w,h)*.22;
  x.save();
  x.fillStyle = alert ? 'rgba(239,78,91,.22)' : color+'22'; rr(x, X, Y, w, h, 10*sc); x.fill();
  x.strokeStyle = alert ? '#F04A5A' : color; x.lineWidth = 2*sc; x.setLineDash([6*sc,6*sc]); rr(x, X, Y, w, h, 10*sc); x.stroke(); x.setLineDash([]);
  x.lineWidth=5*sc; x.lineCap='round'; x.beginPath();
  [[X,Y,1,1],[X+w,Y,-1,1],[X,Y+h,1,-1],[X+w,Y+h,-1,-1]].forEach(([cx,cy,dx,dy])=>{ x.moveTo(cx,cy+dy*L); x.lineTo(cx,cy); x.lineTo(cx+dx*L,cy); });
  x.stroke();
  x.font=`700 ${14*sc}px Plus Jakarta Sans`; const tw=x.measureText(label).width, ph=24*sc, ly = Y-ph-6*sc < 0 ? Y+6*sc : Y-ph-6*sc;
  x.fillStyle = alert ? '#F04A5A' : color; rr(x, X, ly, tw+20*sc, ph, 12*sc); x.fill();
  x.fillStyle='#fff'; x.textBaseline='middle'; x.fillText(label, X+10*sc, ly+ph/2+1);
  x.beginPath(); x.arc(X+w/2, Y+h, 5*sc, 0, 7); x.fillStyle='#fff'; x.fill(); x.lineWidth=3*sc; x.strokeStyle=alert?'#F04A5A':color; x.stroke();
  x.restore();
}
function drawOverlay(t){
  const W=ov.width, H=ov.height, sc=W/640; octx.clearRect(0,0,W,H);
  if (!Cam.on && !Photo.on) return;
  const showLines = S.mode==='live' || S.step==='line';
  const calCol = Cal.state==='calib' ? '#FFB020' : Cal.state==='found' ? '#22B573' : Cal.state==='search' ? '#8B95B2' : null;
  if (showLines && !(S.mode==='live' && Cal.state==='calib' && !S.lines.some(l=>l._tape))) S.lines.forEach(l0 => { const l={...lineOf(l0), name:l0.name}; drawLine(octx, {x:l.a.x*W, y:l.a.y*H}, {x:l.b.x*W, y:l.b.y*H}, S.mode==='live' ? (calCol || (Sig.state==='R'?'#F04A5A':Sig.state==='Y'?'#E0A800':'#22B573')) : '#3D6BFF', l.name, sc, S.mode==='live'); });
  if (S.mode==='train' && S.step==='jump'){
    const b=roiBox(W,H); octx.save(); octx.setLineDash([10*sc,8*sc]); octx.lineWidth=3*sc; octx.strokeStyle='#F04A5A'; octx.strokeRect(b.x,b.y,b.w,b.h); octx.setLineDash([]);
    octx.font=`800 ${14*sc}px Plus Jakarta Sans`; const tx='Line-jump AI looks here', tw=octx.measureText(tx).width; octx.fillStyle='#F04A5A'; rr(octx, b.x+6*sc, b.y+6*sc, tw+18*sc, 24*sc, 12*sc); octx.fill(); octx.fillStyle='#fff'; octx.textBaseline='middle'; octx.fillText(tx, b.x+15*sc, b.y+18*sc+1); octx.restore();
    S.lines.forEach(l0=>{ const l=lineOf(l0); drawLine(octx, {x:l.a.x*W, y:l.a.y*H}, {x:l.b.x*W, y:l.b.y*H}, '#3D6BFF', l0.name, sc, false); });
  }
  if (S.mode==='live'){
    octx.save(); octx.setLineDash([5*sc,5*sc]); octx.lineWidth=1.5*sc; octx.strokeStyle='rgba(98,107,137,.55)'; octx.fillStyle='rgba(98,107,137,.10)';
    S.ignore.forEach(z=>{ octx.fillRect(z.x*W,z.y*H,z.w*W,z.h*H); octx.strokeRect(z.x*W,z.y*H,z.w*W,z.h*H); }); octx.restore();
    if (BgLearn.until){ octx.fillStyle='rgba(255,176,32,.18)'; octx.fillRect(0,0,W,H); }
    if (zoneOn() && (Cal.state==='locked' || Cal.state==='search')) S.lines.forEach(ln=>drawZones(octx, ln, W, H, sc));
    for (const tr of tracks){ if (tr.missed>2 || tr.seen<3) continue;   // a box must be there for 3 looks in a row (no flicker ghosts)
      const c = tr.label && clsById('v', tr.label), alert = t - tr.flash < 1500 && Sig.state==='R';
      const base = VEHICLE_CATS.has(tr.cat) ? tr.cat[0].toUpperCase()+tr.cat.slice(1) : 'Vehicle';
      const label = c ? `${c.name} ${Math.round(tr.conf*100)}% · #${tr.id}` : `${base}${S.vSamples.length?' (not trained)':''} · #${tr.id}`;
      drawBox(octx, tr, c ? c.color : '#3D6BFF', label, sc, alert);
    }
  }
}
/* =====================================================================
   PHOTO MODE (Live) – run the whole live AI on uploaded photos
   ===================================================================== */
const MAX_PHOTOS = 100;
async function photoStart(files){
  if (files.length > MAX_PHOTOS){ toast(`That's ${files.length} photos – using the first ${MAX_PHOTOS}.`, 'warn'); files = files.slice(0, MAX_PHOTOS); }
  if (files.length > 10) toast(`Loading ${files.length} photos…`);
  const list=[];
  for (const f of files){
    try{
      // shrink big phone photos so 40+ photos fit in memory
      const im=await fileToImg(f), sc=Math.min(1, 1280/im.naturalWidth), c=document.createElement('canvas');
      c.width=Math.round(im.naturalWidth*sc); c.height=Math.round(im.naturalHeight*sc); c.getContext('2d').drawImage(im,0,0,c.width,c.height);
      URL.revokeObjectURL(im.src); list.push({img:c, name:f.name});
    }catch(e){ console.warn('skip', f.name, e); }
  }
  if (!list.length) return;
  for (let i=list.length-1;i>0;i--){ const j=Math.random()*(i+1)|0; [list[i],list[j]]=[list[j],list[i]]; }   // jumble the order
  const wasOn=Photo.on; Object.assign(Photo, {list, i:0, on:true}); SRC=photoC;
  showPhoto(0); send('SLEEP,0'); loadMP();
  if (!wasOn || Cal.state==='idle' || Cal.state==='failed') startCalibration();
  logEv(`🖼️ Photo mode: ${list.length} photo${list.length>1?'s':''} in random order`, 'var(--blue)');
  toast(`Photo mode: ${list.length} photo${list.length>1?'s':''} shuffled – use ▶ or ⏵ Auto to go through them`, 'ok');
}
function showPhoto(i){
  Photo.i=(i+Photo.list.length)%Photo.list.length; const {img}=Photo.list[Photo.i];
  photoC.width=img.naturalWidth||img.width; photoC.height=img.naturalHeight||img.height; photoC.getContext('2d').drawImage(img,0,0);
  ov.width=photoC.width; ov.height=photoC.height; setStageAR(photoC.width, photoC.height);
  photoC.classList.remove('hide'); $('#stage').classList.add('photo'); tracks=[]; LW.base={}; Judge.hist=[]; Judge.armed=true; Judge.last=0;
  camUI(); renderPhotoBar(); renderHud();
}
function photoStop(){
  clearInterval(Photo.auto); Photo.auto=null; Photo.on=false; SRC=video; photoC.classList.add('hide'); $('#stage').classList.remove('photo'); tracks=[]; LW.base={}; Judge.hist=[];
  if (Cam.on){ ov.width=video.videoWidth||1280; ov.height=video.videoHeight||720; setStageAR(ov.width, ov.height); if (S.mode==='live') startCalibration(); }
  else { Hold.on=false; Judge.viol=false; if (camFeat()) send('SLEEP,1'); Cal.state='idle'; renderCal(); }
  camUI(); renderPhotoBar(); logEv('🖼️ Photo mode ended', 'var(--muted)');
}
function renderPhotoBar(){
  const el=$('#photoBar'); if (!el) return;
  el.classList.toggle('hidden', !Photo.on);
  if (!Photo.on) return;
  const n=Photo.list.length, cur=Photo.list[Photo.i];
  el.innerHTML = `<span class="pb-t">🖼️ ${Photo.i+1}/${n}<small>${esc(cur.name)}</small></span>
    ${n>1?`<button data-act="phPrev" title="Previous">◀</button><button data-act="phNext" title="Next">▶</button><button data-act="phAuto" class="${Photo.auto?'on':''}" title="Next photo every 3 s">${Photo.auto?'⏸ Auto':'⏵ Auto'}</button>`:''}
    <button data-act="phStop" title="Back to the camera">✕</button>`;
}
document.addEventListener('change', e => { const el=e.target.closest('[data-photo]'); if (!el) return; const files=[...el.files]; el.value=''; if (files.length) photoStart(files); });

/* =====================================================================
   LIVE CALIBRATION
   camera on → find the stop line on the tape (vehicles are NOT detected yet)
   → line steady → "Lock line & start" → vehicles are detected, the line keeps following the tape
   ===================================================================== */
const Cal = { state:'idle', hist:[], t0:0, lostT:0, prog:0 };
function startCalibration(){
  if (S.mode!=='live' || !(Cam.on || Photo.on)){ Cal.state='idle'; renderCal(); return; }
  tracks=[]; Hold.on=false; LW.base={};
  if (!S.lines.length){ Cal.state='noline'; renderCal(); return; }
  S.lines.forEach(l=>{ l._tape=null; });
  if (!S.settings.det.autoAlign){ S.lines.forEach(l=>{ l._a=l._b=null; }); Object.assign(Cal, {state:'found', hist:[], t0:performance.now(), lostT:0, prog:1}); renderCal(); return; }   // follow switched off: use the line exactly where it was drawn
  Object.assign(Cal, {state:'calib', hist:[], t0:performance.now(), lostT:0, prog:0}); renderCal();
}
/* =====================================================================
   EMPTY-ROAD DETECTOR (backup for MediaPipe)
   Remembers what the empty road looks like. Anything new on it (a toy car, even on
   the black tape) shows up as a "blob" and gets a box.
   ===================================================================== */
const BGM = { c:document.createElement('canvas'), w:160, h:90, base:null, age:null, ready:false, last:[] };
function bgFrame(src){
  const W=src.videoWidth||src.naturalWidth||src.width, H=src.videoHeight||src.naturalHeight||src.height;
  BGM.h=Math.max(30, Math.round(BGM.w*H/W)); BGM.c.width=BGM.w; BGM.c.height=BGM.h;
  const x=BGM.c.getContext('2d',{willReadFrequently:true}); x.drawImage(src,0,0,BGM.w,BGM.h); return x.getImageData(0,0,BGM.w,BGM.h).data;
}
function bgCapture(src){
  const d=bgFrame(src||video), n=BGM.w*BGM.h; BGM.base=new Float32Array(n*3); BGM.age=new Uint16Array(n);
  for (let i=0;i<n;i++){ BGM.base[i*3]=d[i*4]; BGM.base[i*3+1]=d[i*4+1]; BGM.base[i*3+2]=d[i*4+2]; }
  BGM.ready=true; BGM.shakeT=0;
  const l0=S.lines[0]; BGM.at = l0 ? (({a,b})=>({a:{...a}, b:{...b}}))(lineOf(l0)) : null;   // where the line was when the empty road was learned
}
function blobDetect(src){
  if (!BGM.ready) return [];
  src=src||video; const d=bgFrame(src), w=BGM.w, h=BGM.h, n=w*h, B=BGM.base, fg=new Uint8Array(n);
  // the camera brightens / darkens the whole picture by itself – undo that before comparing
  let sc=0, sb=0; for (let i=0;i<n;i+=2){ sc+=d[i*4]+d[i*4+1]+d[i*4+2]; sb+=B[i*3]+B[i*3+1]+B[i*3+2]; }
  const k=clamp(sb/(sc||1), .6, 1.6);
  const holding = Hold.on || Zone.viol || Judge.viol, parkT = 900;   // ~1 minute at the detection rate
  const differs=(i,j)=>{ const r=d[i*4]*k, g=d[i*4+1]*k, b=d[i*4+2]*k, r0=B[j*3], g0=B[j*3+1], b0=B[j*3+2];
    const s=r+g+b+1, s0=r0+g0+b0+1, dl=Math.abs(s-s0)/3, dc=(Math.abs(r/s-r0/s0)+Math.abs(g/s-g0/s0)+Math.abs(b/s-b0/s0))*255;   // colour change (ignores soft shadows)
    return dc>34 && (s>90 || s0>90) || dl>70; };
  for (let i=0;i<n;i++){
    const x=i%w, y=(i/w)|0;
    // a pixel only counts as "new" if it matches NONE of the empty-road pixels around it:
    // a camera that shakes by a pixel then no longer makes the tape edges look like vehicles
    const changed=differs(i,i); let on=changed;
    if (on) for (let dy=-1; dy<=1 && on; dy++) for (let dx=-1; dx<=1; dx++){ if (!dx && !dy) continue; const xx=x+dx, yy=y+dy; if (xx<0||yy<0||xx>=w||yy>=h) continue; if (!differs(i, yy*w+xx)){ on=false; break; } }
    if (on){ fg[i]=1; if (++BGM.age[i]>parkT && !holding){ for (let j=0;j<3;j++) B[i*3+j]+=(d[i*4+j]-B[i*3+j])*.05; } }   // left on the road for ~1 minute → becomes road (never while red is held for it)
    else if (!changed){ BGM.age[i]=0; for (let j=0;j<3;j++) B[i*3+j]+=(d[i*4+j]-B[i*3+j])*.03; }                    // unchanged pixel: slowly follow the room light
    // changed, but only explained by a tiny camera shake (e.g. the edge of a vehicle): leave the empty-road memory alone,
    // otherwise a vehicle standing still is slowly "eaten" from its edges inwards and disappears
  }
  // close small gaps (dilate), then find connected blobs
  const m=new Uint8Array(n);
  for (let y=1;y<h-1;y++) for (let x=1;x<w-1;x++){ const k=y*w+x; if (fg[k]||fg[k-1]||fg[k+1]||fg[k-w]||fg[k+w]) m[k]=1; }
  BGM.mask=m; BGM.maskT=performance.now();
  let on=0; for (let i=0;i<n;i++) on+=fg[i]; BGM.frac=on/n;
  if (BGM.frac>.3){
    if (!BGM.shakeFrom) BGM.shakeFrom=BGM.maskT;
    // still "all new" after 3 s (the room light changed a lot, or the camera now points elsewhere): learn the road again – never while red is held
    if (BGM.maskT-BGM.shakeFrom>3000 && !holding){ bgCapture(src); BGM.shakeFrom=0; Zone.st={}; Zone.occ={}; LW.base={}; logEv('📷 The picture changed a lot – re-learned the empty road', 'var(--blue)'); }
    BGM.shakeT=BGM.maskT; BGM.last=[]; return [];
  }
  BGM.shakeFrom=0;   // most of the picture looks new → the camera moved / shook, nothing is a vehicle
  const seen=new Uint8Array(n), st=new Int32Array(n), out=[], SW=src.videoWidth||src.naturalWidth||src.width, SH=src.videoHeight||src.naturalHeight||src.height;
  const pl=new Int32Array(n), Lc=i=>(d[i*4]+d[i*4+1]+d[i*4+2])*k/3, Lb=i=>(B[i*3]+B[i*3+1]+B[i*3+2])/3;
  const grad=(L,i)=>{ const x=i%w, y=(i/w)|0, xa=Math.max(0,x-2), xb=Math.min(w-1,x+2), ya=Math.max(0,y-2), yb=Math.min(h-1,y+2);
    return Math.max(Math.abs(L(y*w+xb)-L(y*w+xa)), Math.abs(L(yb*w+x)-L(ya*w+x))); };
  for (let i=0;i<n;i++){ if (!m[i]||seen[i]) continue; let sp=0, cnt=0, x0=w, y0=h, x1=0, y1=0; st[sp++]=i; seen[i]=1;
    while (sp){ const k=st[--sp], x=k%w, y=(k/w)|0; pl[cnt++]=k; if(x<x0)x0=x; if(x>x1)x1=x; if(y<y0)y0=y; if(y>y1)y1=y;
      for (const q of [k-1,k+1,k-w,k+w]) if (q>=0 && q<n && m[q] && !seen[q] && Math.abs((q%w)-x)<=1){ seen[q]=1; st[sp++]=q; } }
    // GHOST check: when a vehicle that was in the "empty road" memory drives away, the bare road it leaves
    // looks "new". A real object has a sharp outline in the live picture; a ghost has its outline only in the
    // memory, while the live picture there is plain road → put the live picture into the memory, it is not a vehicle
    let gC=0, gB=0, nb=0;
    for (let j=0;j<cnt;j++){ const q=pl[j], x=q%w; if ((x>0&&!m[q-1]) || (x<w-1&&!m[q+1]) || (q>=w&&!m[q-w]) || (q<n-w&&!m[q+w])){ gC+=grad(Lc,q); gB+=grad(Lb,q); nb++; } }
    if (nb){ gC/=nb; gB/=nb; }
    if (nb && gB>12 && gB>2.5*gC){
      for (let j=0;j<cnt;j++){ const q=pl[j]; m[q]=0; BGM.age[q]=0; for (let c=0;c<3;c++) B[q*3+c]=d[q*4+c]*k; }
      continue;
    }
    const bw=x1-x0+1, bh=y1-y0+1, fill=cnt/(bw*bh);
    if (cnt < n*.004 || fill < .3) continue;
    const box={x:x0/w*SW, y:y0/h*SH, w:bw/w*SW, h:bh/h*SH, cat:'vehicle', score:.5, blob:true};
    if (shapeOk(box, SW, SH)) out.push(box);
  }
  BGM.last=out; return out;
}
/* =====================================================================
   ZONE WATCHER – spots red-light jumps without MediaPipe
   Two strips run along the stop line: the WAIT side and the PAST-THE-LINE side.
   Each strip is compared with the empty road. Something new in the PAST strip on RED
   = a red-light jump; the red light is held until that strip is empty again.
   Which side is "wait" is learned from the first vehicle that drives over
   (or set with the "Swap sides" button).
   ===================================================================== */
const ZONE = { gap:.02, width:.14, on:.30, off:.15 };   // a piece of the strip is "covered" above 30 %, "clear" again below 15 %
const Zone = { st:{}, viol:false, rule:null, occ:{}, reset(){ this.st={}; this.viol=false; this.rule=null; this.occ={}; } };
const zoneMode = () => S.settings.det.jumpMode==='zone' || (S.settings.det.jumpMode==='both' && !judgeActive());
const zoneOn = () => S.mode==='live' && zoneMode() && SRC===video && BGM.ready && !!S.lines.length;
/* how much of the strip on side s (+1/-1) of line ln is covered by something new.
   The strip is cut into 24 pieces along the line and the MOST covered piece counts – so a thin toy
   (a battery, a pencil…) standing in one place counts as much as a wide car. */
const ZSEG = 24;
function zoneFill(ln, s){
  const m=BGM.mask; if (!m) return 0;
  const w=BGM.w, h=BGM.h, A=VW()/VH(), L=lineOf(ln), ax=L.a.x*A, ay=L.a.y, bx=L.b.x*A, by=L.b.y, dx=bx-ax, dy=by-ay, l2=dx*dx+dy*dy||1, len=Math.sqrt(l2);
  const on=new Uint16Array(ZSEG), n=new Uint16Array(ZSEG);
  for (let y=0;y<h;y++){ const py=(y+.5)/h; for (let x=0;x<w;x++){ const px=(x+.5)/w*A;
    const d=(dx*(py-ay)-dy*(px-ax))/len*s; if (d<ZONE.gap || d>ZONE.width) continue;
    const tp=((px-ax)*dx+(py-ay)*dy)/l2; if (tp<0 || tp>=1) continue;
    const k=(tp*ZSEG)|0; n[k]++; if (m[y*w+x]) on[k]++; } }
  let best=0; for (let k=0;k<ZSEG;k++){ if (n[k]<4) continue; const f=on[k]/n[k]; if (f>best) best=f; }
  return best;
}
/* does the AI (MediaPipe) see a vehicle right now, and is any of them past line ln?
   null = the AI sees no vehicle (e.g. a battery or a toy it doesn't know) → only the pixel watcher decides */
function aiPast(ln, past){
  const seen=tracks.filter(tr=>tr.ai && tr.missed===0 && tr.seen>=3); if (!seen.length) return null;
  const W=VW(), H=VH(), L=lineOf(ln), ax=L.a.x*W, ay=L.a.y*H, bx=L.b.x*W, by=L.b.y*H, len=Math.hypot(bx-ax,by-ay)||1;
  const dist=(x,y)=>((bx-ax)*(y-ay)-(by-ay)*(x-ax))/len/H*past;
  return seen.some(tr=>Math.max(dist(tr.x,tr.y), dist(tr.x+tr.w,tr.y), dist(tr.x,tr.y+tr.h), dist(tr.x+tr.w,tr.y+tr.h)) > ZONE.gap+.03);
}
function zoneStep(t){
  if (!BGM.mask || t-(BGM.maskT||0)>500) return;
  if (t-(BGM.shakeT||0) < 1000) return;   // the camera just moved: don't judge crossings until the picture is steady
  for (const ln of S.lines){
    const z = Zone.st[ln.id] || (Zone.st[ln.id] = {occ:{1:false,'-1':false}, run:{1:0,'-1':0}, last:null, clearT:0, peak:0, resid:{1:0,'-1':0}});
    const past = ln.behind ? -ln.behind : null, fs={};
    for (const s of [1,-1]){
      const f=fs[s]=zoneFill(ln, s); Zone.occ[ln.id+':'+s]=f;
      if (f<=ZONE.off) z.resid[s]=0;
      // after a vehicle went back, a little of it may still poke over the line: it must come clearly further again to count as a new jump
      const want = z.occ[s] ? f>ZONE.off : f>Math.max(ZONE.on, z.resid[s]+.25);   // switch on at 30 %, off below 15 % (no flicker)
      if (want!==z.occ[s]){ if (++z.run[s] < (want?2:4)) continue; z.occ[s]=want; z.run[s]=0; zoneEdge(ln, z, s, want, t); }
      else z.run[s]=0;
    }
    // hold ends when the vehicle went back: the strip past the line is clear, OR most of what
    // was standing there has left (its nose or shadow may still touch the line – that is not a jump)
    if (Zone.viol && past){
      const f=fs[past]; if (z.occ[past] && f>z.peak) z.peak=f;
      // …or the AI can see the vehicle and it is back behind the line (the pixels may still show a "ghost" where it stood)
      const back = !z.occ[past] || f < Math.max(ZONE.off, z.peak*.45) || aiPast(ln, past)===false;
      if (back){ if (!z.clearT) z.clearT=t; if (t-z.clearT>600){
        Zone.viol=false; z.clearT=0; z.peak=0;
        if (z.occ[past]){ z.occ[past]=false; z.run[past]=0; z.resid[past]=f; }
        logEv('↩️ The vehicle went back behind the line – red can finish now', 'var(--green)'); } }
      else z.clearT=0;
    }
    else { z.clearT=0; z.peak=0; }
  }
  renderHud();
}
function zoneEdge(ln, z, s, on, t){
  if (!on) return;
  const other=-s;
  if (ln.behind){                       // we know the wait side: anything arriving past the line = a crossing
    if (s===-ln.behind){
      if (aiPast(ln, s)===false) return;   // the AI can see the vehicle and it is NOT past the line: a shadow / ghost, not a jump
      crossedLine(Zone, 'Zone watcher', ln);
    }
    return;
  }
  // wait side not known yet: learn it from a vehicle that drives from one strip into the other
  if (!z.occ[other]) { z.last={s, t}; return; }
  if (z.last && z.last.s===other && t-z.last.t<5000){
    ln.behind=other; DB.put('lines', plainLine(ln));
    logEv(`🧭 Learned the direction: vehicles wait on the ${other>0?'first':'second'} side of “${esc(ln.name)}” (use “Swap sides” if wrong)`, 'var(--blue)');
    crossedLine(Zone, 'Zone watcher', ln);
  }
}
function swapSides(){
  if (!S.lines.length){ toast('Save a road line first'); return; }
  S.lines.forEach(ln=>{ ln.behind = ln.behind ? -ln.behind : 1; DB.put('lines', plainLine(ln)); }); Zone.reset();
  toast('Swapped: the blue strip is where vehicles wait, the red strip is past the line', 'ok');
}
/* share of a box (in camera pixels) that is new compared with the empty road */
function boxFill(d, W, H){
  const m=BGM.mask; if (!m) return 1;
  const w=BGM.w, h=BGM.h, x0=clamp(Math.floor(d.x/W*w),0,w-1), x1=clamp(Math.ceil((d.x+d.w)/W*w),0,w), y0=clamp(Math.floor(d.y/H*h),0,h-1), y1=clamp(Math.ceil((d.y+d.h)/H*h),0,h);
  let on=0, n=0; for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++){ n++; on+=m[y*w+x]; } return n ? on/n : 0;
}
/* MediaPipe boxes + empty-road blobs that MediaPipe missed */
function detectAll(){
  let dets = MP.ready ? detect(SRC) : [];
  if (!(S.settings.det.motion || zoneMode()) || !BGM.ready || SRC!==video) return dets;   // empty-road compare only works on the live camera
  const W=VW(), H=VH();
  let blobs=blobDetect(video);
  // a MediaPipe box only counts if something there is NEW compared with the empty road
  // (MediaPipe sometimes boxes the end of the tape, a mark or a shadow – those were there on the empty road too)
  dets = dets.filter(d=>boxFill(d, W, H) > .06);
  if (S.ignore.length) blobs=blobs.filter(b=>S.ignore.every(z=>iou(b,{x:z.x*W,y:z.y*H,w:z.w*W,h:z.h*H})<.35));
  const extra=blobs.filter(b=>dets.every(d=>iou(b,d)<.25 && !(b.x>=d.x-5 && b.y>=d.y-5 && b.x+b.w<=d.x+d.w+5 && b.y+b.h<=d.y+d.h+5)));
  return dets.concat(extra);
}

function lockLine(){
  if ((S.settings.det.motion || zoneMode()) && SRC===video) bgCapture(video);
  Zone.reset();
  Cal.state='locked'; tracks=[]; LW.base={}; renderCal();
  logEv('🔒 Stop line locked – the AI is now watching for vehicles', 'var(--blue)'); toast('🔒 Line locked – vehicle detection started', 'ok');
}
function calStep(t){
  if (Cal.state==='calib'){
    alignLines(true);
    const ln=S.lines[0], L=ln._tape ? lineOf(ln) : null;
    Cal.hist.push(L ? {x:(L.a.x+L.b.x)/2, y:(L.a.y+L.b.y)/2, ang:Math.atan2(L.b.y-L.a.y, L.b.x-L.a.x)} : null); if (Cal.hist.length>8) Cal.hist.shift();
    const ok=Cal.hist.filter(Boolean), last=ok[ok.length-1];
    const steady = last ? ok.filter(h=>Math.hypot(h.x-last.x, h.y-last.y)<.04 && Math.abs(h.ang-last.ang)<.12).length : 0;
    Cal.prog = Math.min(1, steady/5);
    if (steady>=5){ Cal.state='found'; logEv('✅ Stop line found on the tape', 'var(--green)'); if (Photo.on){ lockLine(); return; } }
    else if (t-Cal.t0>20000) Cal.state='failed';
    renderCal();
  } else if (Cal.state==='found'){ if (S.settings.det.autoAlign) alignLines(true); }
  else if (Cal.state==='locked' || Cal.state==='search'){
    alignLines(false);
    if (LW.lock){ Cal.lostT=0; if (Cal.state==='search'){ Cal.state='locked'; tracks.forEach(tr=>{ tr.side={}; }); LW.base={}; logEv('🎯 Found the stop line again', 'var(--green)'); renderCal(); } }
    else { if (!Cal.lostT) Cal.lostT=t; if (Cal.state==='locked' && t-Cal.lostT>2000){ Cal.state='search'; logEv('📷 Camera moved – finding the stop line again…', 'var(--sun)'); renderCal(); } }
  }
}
const detecting = () => Cal.state==='locked' || Cal.state==='noline-go';
function renderCal(){
  const el=$('#calib'), st=Cal.state; if (!el) return;
  const pct=Math.round(Cal.prog*100);
  const box = {
    calib:`<div class="calring" style="--p:${pct}"><span>${pct}%</span></div><div><b>Finding the stop line…</b><p>Hold the camera still, tape in view · <button class="lnk" data-act="useSaved">use saved line</button></p></div>`,
    found:`<div class="calok">✓</div><div><b>Stop line found!</b><p>Take the vehicles <b>off the road</b>, check the line sits on the tape, then lock it. (The AI remembers the empty road.)</p><div class="row" style="margin-top:10px"><button class="btn green" data-act="lockLine">🔒 Lock line &amp; start</button><button class="btn sm" data-act="recal">↻ Recalibrate</button></div></div>`,
    failed:`<div class="calok bad">!</div><div><b>Can't find the ${tapeName(S.lines[0])} tape</b><p>Make sure the camera can see the whole line, with good light.</p><div class="row" style="margin-top:10px"><button class="btn sun" data-act="recal">↻ Try again</button><button class="btn sm" data-act="useSaved">Use the saved line</button></div></div>`,
    noline:`<div class="calok bad">!</div><div><b>No stop line saved yet</b><p>Draw one in Training → Road line, or watch vehicles without a line.</p><div class="row" style="margin-top:10px"><button class="btn blue" data-act="goLine">Draw a line</button><button class="btn sm" data-act="noLineGo">Start without a line</button></div></div>`
  }[st];
  el.classList.toggle('hidden', !box || S.mode!=='live' || !(Cam.on || Photo.on));
  if (box) el.innerHTML = box;
  const rb=$('#recalBtn'); if (rb) rb.classList.toggle('hidden', !(st==='locked' || st==='search'));
  renderHud();
}
function loop(t){
  requestAnimationFrame(loop);
  const live = S.mode==='live' && (Photo.on || (Cam.on && video.readyState>=2));
  if (live && t-(LW.alignT||0)>250){ LW.alignT=t; try{ calStep(t); }catch(e){ console.warn(e); } }
  if (live && Cal.state==='search') holdStep(t);   // keep a red-light hold going while the line is found again
  if (live && detecting() && (MP.ready || zoneMode()) && t-lastDetT>70){   // vehicles are only detected after the line is locked
    lastDetT=t;
    try{ if (BgLearn.until) bgStep(t); else { updateTracks(detectAll(), t); if (zoneOn()) zoneStep(t); else lineWatch(t); judgeStep(t); } } catch(e){ console.warn(e); }
  }
  // redraw the boxes at most ~30 times a second (the AI only updates ~14×/s), and once more when the camera stops
  const camOn = Cam.on || Photo.on;
  if (camOn ? t-ovT>=32 : ovWasOn){ ovT=t; ovWasOn=camOn; drawOverlay(t); }
}
let ovT=0, ovWasOn=true;

/* =====================================================================
   EVENT LOG + TOASTS
   ===================================================================== */
function logEv(html, color, quiet){
  const el=$('#log'), d=document.createElement('div'); d.className='ev'; d.style.setProperty('--c', color||'var(--blue)');
  d.innerHTML = `<time>${new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'})}</time><span>${html}</span>`;
  el.prepend(d); while (el.children.length>80) el.lastChild.remove();
}
function toast(msg, kind){
  const c = {ok:'var(--green)', bad:'var(--red)', warn:'var(--sun)'}[kind] || 'var(--teal)';
  const t=document.createElement('div'); t.className='toast'; t.style.setProperty('--c', c); t.innerHTML = msg;
  $('#toasts').append(t); while ($('#toasts').children.length>4) $('#toasts').firstChild.remove();
  setTimeout(()=>{ t.classList.add('out'); setTimeout(()=>t.remove(), 320); }, 3200);
}

/* =====================================================================
   TRAIN STEP UI
   ===================================================================== */
const ALGO_TXT = {
  j:{knn:k=>`<b>K-Nearest Neighbours (k=${k})</b> · the strip around the stop line becomes 1024 numbers (MobileNet-V3); the ${k} most similar line photos vote: behind, crossed or empty.`,
     nn:()=>`<b>Neural Network</b> · the strip around the stop line becomes 1024 numbers (MobileNet-V3) and a small neural network decides: behind, crossed or empty.`},
  v:{knn:k=>`<b>K-Nearest Neighbours (k=${k})</b> · MediaPipe EfficientDet boxes the object, MobileNet-V3 turns it into 1024 numbers, then the AI finds the ${k} most similar training photos and lets them vote.`,
     nn:()=>`<b>Neural Network</b> · MediaPipe EfficientDet boxes the object, MobileNet-V3 turns it into 1024 numbers, then a small neural network (1 hidden layer) that learned from your photos picks the vehicle.`},
  s:{knn:k=>`<b>K-Nearest Neighbours (k=${k})</b> · the mic sound is split into 32 frequency bands (a “sound fingerprint”), then the ${k} closest recorded clips vote.`,
     nn:()=>`<b>Neural Network</b> · the 32-band sound fingerprint goes through a small neural network (32 hidden neurons) trained on your clips.`}
};
const algoName = kind => algoOf(kind)==='nn' ? 'Neural Network' : `KNN (k=${kOf(kind)})`;
function renderAI(){
  const rows = kind => { const B=Brain[kind], c = kind==='v'?{c:'var(--peach-d)',s:'var(--peach-s)',i:'i-car',t:'Vehicles'}:kind==='s'?{c:'var(--lilac-d)',s:'var(--lilac-s)',i:'i-wave',t:'Sounds'}:{c:'var(--red-d)',s:'var(--red-s)',i:'i-signal',t:'Line jump'};
    const status = !samplesOf(kind).length ? 'no data yet' : B.acc!=null ? `accuracy ${Math.round(B.acc*100)}%${B.stale?' · new data, train again':''}` : B.stale ? 'press Train AI' : B.info;
    return `<div class="ai-row ${kind==='s'?'snd-only':'cam-only'}" style="--c:${c.c};--c-s:${c.s}"><span class="ic">${icon(c.i)}</span><div class="grow"><b>${c.t}: ${algoName(kind)}</b><span>${status}</span></div></div>`; };
  const vis = `<div class="ai-row cam-only" style="--c:var(--blue-d);--c-s:var(--blue-s)"><span class="ic">${icon('i-snap')}</span><div class="grow"><b>Tracker: Google MediaPipe</b><span>EfficientDet-Lite0 object detector + MobileNet-V3 features</span></div></div>`;
  $('#aiRows').innerHTML = vis + rows('v') + rows('s') + rows('j'); $('#aiRows2').innerHTML = vis + rows('v') + rows('s') + rows('j');
  const acc = (kind, el, elt) => { const B=Brain[kind]; $(el).textContent = B.acc!=null ? Math.round(B.acc*100)+'%' : '—'; $(elt).textContent = !samplesOf(kind).length ? 'no data yet' : B.trained ? (B.stale?'new data – train again':B.info) : 'not trained'; };
  acc('v','#accV','#accVt'); acc('s','#accS','#accSt'); acc('j','#accJ','#accJt'); $('#kJwrap').style.display = algoOf('j')==='knn'?'flex':'none';
  $('#kVwrap').style.display = S.algo.v==='knn'?'flex':'none'; $('#kSwrap').style.display = S.algo.s==='knn'?'flex':'none';
  $('#explain').innerHTML = `🚗 ${ALGO_TXT.v[S.algo.v](S.algo.kv)}<br><br>🔊 ${ALGO_TXT.s[S.algo.s](S.algo.ks)}<br><br>🚦 ${ALGO_TXT.j[algoOf('j')](kOf('j'))}`;
  $('#dataSum').textContent = `${S.vSamples.length} vehicle photos · ${S.sSamples.length} sound clips`;
  renderViz(false);
}
function renderViz(run){
  const isNN = S.algo.v==='nn' || S.algo.s==='nn', el=$('#brainviz'); el.classList.toggle('run', !!run);
  if (isNN){
    const L=[[4,'#3D6BFF'],[6,'#9C8CFF'],[3,'#10B5AE']], X=[60,250,440]; let ln='', nd='';
    const pos = L.map(([n],li)=>Array.from({length:n},(_,i)=>({x:X[li], y:20+(i+.5)*(160/n)})));
    for (let l=0;l<2;l++) pos[l].forEach(a=>pos[l+1].forEach(b=> ln+=`<line class="ln" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`));
    pos.forEach((col,li)=>col.forEach((p,i)=> nd+=`<circle class="nd" cx="${p.x}" cy="${p.y}" r="11" fill="${L[li][1]}" style="animation-delay:${(li*3+i)*80}ms"/>`));
    el.innerHTML = `<svg viewBox="0 0 500 200">${ln}${nd}<text x="60" y="196" text-anchor="middle" font-size="12" fill="#5D6787">numbers in</text><text x="250" y="196" text-anchor="middle" font-size="12" fill="#5D6787">hidden neurons</text><text x="440" y="196" text-anchor="middle" font-size="12" fill="#5D6787">answer</text></svg>`;
  } else {
    let dots=''; const groups=[['#FF7A59',120,70],['#10B5AE',300,120],['#9C8CFF',390,55]];
    groups.forEach(([c,cx,cy],g)=>{ for (let i=0;i<9;i++){ const a=i*0.7+g, r=18+((i*37)%22); dots+=`<circle class="nd" cx="${cx+Math.cos(a)*r}" cy="${cy+Math.sin(a)*r}" r="7" fill="${c}" style="animation-delay:${i*60}ms"/>`; } });
    el.innerHTML = `<svg viewBox="0 0 500 200">${dots}<circle cx="215" cy="100" r="62" fill="none" stroke="#1A2340" stroke-dasharray="5 6" class="ln" stroke-width="2"/><circle cx="215" cy="100" r="10" fill="#1A2340"/><text x="215" y="190" text-anchor="middle" font-size="12" fill="#5D6787">new example ● looks at its nearest neighbours and they vote</text></svg>`;
  }
}
async function trainAll(silent){
  const btn=$('#trainBtn'), bar=$('#trainBar'); btn.disabled=true; renderViz(true);
  try{
    await trainKind('v', p=>bar.style.width=(p*33)+'%');
    await trainKind('s', p=>bar.style.width=(33+p*33)+'%');
    await trainKind('j', p=>bar.style.width=(66+p*34)+'%');
    const f=a=>a!=null?Math.round(a*100)+'%':'—';
    if (!silent) toast(`AI trained! 🚗 ${f(Brain.v.acc)} · 🔊 ${f(Brain.s.acc)} · 🚦 ${f(Brain.j.acc)}`, 'ok');
  } catch(e){ console.error(e); toast('Training failed: '+e.message, 'bad'); }
  btn.disabled=false; setTimeout(()=>{ bar.style.width='0'; renderViz(false); }, 900); renderAI(); renderCounts();
}

/* =====================================================================
   SETTINGS UI
   ===================================================================== */
const getP = (o,p) => p.split('.').reduce((a,k)=>a[k], o);
const setP = (o,p,v) => { const ks=p.split('.'), last=ks.pop(); ks.reduce((a,k)=>a[k], o)[last]=v; };
const fmt = {'timing.green':v=>v+' s','timing.yellow':v=>v+' s','timing.red':v=>v+' s','timing.maxPhase':v=>v+' s','sound.calib':v=>'+'+v,'sound.gate':v=>v+' dB','det.minScore':v=>v+'%','det.simThresh':v=>v+'%','det.maxBoxes':v=>v,'servoDef.open':v=>v+'°','servoDef.close':v=>v+'°'};
function paintRange(r){ const p=(r.value-r.min)/(r.max-r.min)*100; r.style.setProperty('--p', p+'%'); }
function renderSettings(){
  $$('[data-set]').forEach(el=>{ const v=getP(S.settings, el.dataset.set); if (el.type==='checkbox') el.checked=!!v; else { el.value=v; paintRange(el); const val=el.parentElement.querySelector('.val'); if (val) val.textContent=(fmt[el.dataset.set]||String)(v); } });
  const js=$('#useJudgeSw'); if (js) js.checked = S.settings.det.useJudge && S.settings.det.jumpMode==='both';
  renderCycle(); renderGateCards(); renderDataStats();
}
function renderCycle(){ const T=S.settings.timing; $('#cycle').innerHTML = `<div style="flex:${T.green};background:var(--green)">${T.green}s</div><div style="flex:${T.yellow};background:var(--sun)">${T.yellow}s</div><div style="flex:${T.red};background:var(--red)">${T.red}s</div>`; }
function renderGateCards(){
  $('#gcards').innerHTML = S.settings.servos.map((s,i)=>`<div class="gcard">
    <h4><span>S${i+1}</span><input type="text" value="${esc(s.name)}" data-g="${i}" data-k="name" maxlength="16" style="flex:1;padding:6px 10px"></h4>
    ${i===0 ? `<div class="badge ok" style="justify-content:center">Follows the signal (open on green)</div>` : `<select data-g="${i}" data-k="mode"><option value="reverse"${s.mode==='reverse'?' selected':''}>Opposite of gate 1</option><option value="main"${s.mode==='main'?' selected':''}>Same as gate 1</option></select>`}
    <div class="horn"><div class="hub"></div><div class="h c" style="transform:rotate(${-s.close}deg)"></div><div class="h o" style="transform:rotate(${-s.open}deg)"></div></div>
    <div class="lbl"><span style="color:var(--green-d)">Open angle</span><b>${s.open}°</b></div><input type="range" min="0" max="180" value="${s.open}" data-g="${i}" data-k="open" style="--c:var(--green)">
    <div class="lbl"><span style="color:var(--red-d)">Closed angle</span><b>${s.close}°</b></div><input type="range" min="0" max="180" value="${s.close}" data-g="${i}" data-k="close" style="--c:var(--red)">
    <div class="row"><button class="btn sm" style="flex:1" data-act="testO" data-i="${i}">Test open</button><button class="btn sm" style="flex:1" data-act="testC" data-i="${i}">Test close</button></div>
    <button class="btn sm" data-act="resetServo" data-i="${i}">Reset to default (${S.settings.servoDef.open}° / ${S.settings.servoDef.close}°)</button>
  </div>`).join('');
  $$('#gcards input[type=range]').forEach(paintRange);
}
function optList(arr, sel, any){ return (any?`<option value="any"${sel==='any'?' selected':''}>${any}</option>`:'') + arr.map(o=>`<option value="${o.id}"${o.id===sel?' selected':''}>${esc(o.name)}</option>`).join(''); }
const ruleNm = (arr,id) => (arr.find(o=>o.id===id)||{}).name || '…';
function ruleText(r){   // short version for the live list
  const t = r.trigger==='cross' ? `Crosses ${r.line==='any'?'the line':ruleNm(S.lines,r.line)}` : r.trigger==='loud' ? `Louder than ${r.db} dB` : r.trigger==='sound' ? `Hears ${ruleNm(S.sClasses,r.label)}` : r.trigger==='vehicle' ? `Sees ${ruleNm(S.vClasses,r.label)}` : `${r.n}+ vehicles`;
  const w = r.when==='any' ? '' : ` on ${WHEN[r.when]}`;
  const a = r.action==='holdRed' ? `keep RED till it goes back${+r.sec?` (+${r.sec} s/s)`:''}` : r.action==='addRed' ? `+${r.sec} s red` : r.action==='addGreen' ? `+${r.sec} s green` : r.action==='goRed' ? 'switch to RED' : 'switch to GREEN';
  return `${t}${w}  ›  ${a}`;
}
function renderRuleMini(){
  const on=S.rules.filter(r=>r.on);
  $('#ruleMini').innerHTML = on.map(r=>`<div class="rulemini" data-r="${r.id}"><i></i>${esc(ruleText(r))}</div>`).join('') || '<p class="hint">No rules switched on. Press Edit rules to add some.</p>';
}
function updateRuleHits(){
  const now=performance.now();
  $$('#ruleMini .rulemini').forEach(el=>{ const r=S.rules.find(x=>x.id===el.dataset.r); el.classList.toggle('hit', !!r && ((Hold.on && Hold.rule===r.id) || now-(r._last||-1e9)<1800)); });
}
let draft=[];
function openRules(){ draft = S.rules.map(({_last,...r})=>({...r})); renderRuleList(); $('#rulesScrim').classList.add('on'); $('#drawer').classList.add('on'); }
function closeRules(){ $('#rulesScrim').classList.remove('on'); $('#drawer').classList.remove('on'); }
function ruleSentence(r){
  const nm = (arr,id) => (arr.find(o=>o.id===id)||{}).name || '…';
  const t = r.trigger==='cross' ? `a vehicle crosses <b>${r.line==='any'?'any line':esc(nm(S.lines,r.line))}</b>` : r.trigger==='loud' ? `a sound is louder than <b>${r.db} dB</b>` : r.trigger==='sound' ? `the AI hears <b>${esc(nm(S.sClasses,r.label))}</b>` : r.trigger==='vehicle' ? `the AI sees <b>${esc(nm(S.vClasses,r.label))}</b>` : `<b>${r.n} or more</b> vehicles are on screen`;
  const a = r.action==='holdRed' ? `keep the light <b>RED</b> and the gate <b>closed</b> until the vehicle goes back behind the line${+r.sec?` – adding <b>${r.sec} s</b> every second`:''}` : r.action==='addRed' ? `add <b>${r.sec} seconds</b> to the red light (gate stays closed)` : r.action==='addGreen' ? `add <b>${r.sec} seconds</b> to the green light` : r.action==='goRed' ? `switch the light to <b>RED</b> right away` : `switch the light to <b>GREEN</b> right away`;
  return `When ${t} while the light is <b>${WHEN[r.when]}</b>, ${a}.`;
}
function renderRuleList(){
  const el=$('#ruleList');
  if (!draft.length){ el.innerHTML = `<p class="hint" style="margin-bottom:10px">No rules yet – the signal just loops green → yellow → red. Add one below.</p>`; return; }
  el.innerHTML = draft.map(r=>{
    const sel=(k,opts,v)=>`<select data-k="${k}">${opts.map(([o,t])=>`<option value="${o}"${o===v?' selected':''}>${t}</option>`).join('')}</select>`;
    let param='';
    if (r.trigger==='cross') param = `<select data-k="line">${optList(S.lines, r.line, 'any line')}</select>`;
    if (r.trigger==='loud') param = `<input type="number" min="30" max="130" value="${r.db}" data-k="db"><span>dB</span>`;
    if (r.trigger==='sound') param = S.sClasses.length ? `<select data-k="label"><option value="">choose…</option>${optList(S.sClasses, r.label)}</select>` : `<span class="tag" style="--c-s:var(--sun-s);--c-d:var(--sun-d)">train a sound first</span>`;
    if (r.trigger==='vehicle') param = S.vClasses.length ? `<select data-k="label"><option value="">choose…</option>${optList(S.vClasses, r.label)}</select>` : `<span class="tag" style="--c-s:var(--sun-s);--c-d:var(--sun-d)">train a vehicle first</span>`;
    if (r.trigger==='count') param = `<input type="number" min="1" max="10" value="${r.n||3}" data-k="n"><span>vehicles</span>`;
    const acts = Object.entries(ACT).filter(([k])=>k!=='holdRed' || r.trigger==='cross');
    let ap='';
    if (r.action==='holdRed') ap = `<span>adding</span><input type="number" min="0" max="5" value="${r.sec}" data-k="sec"><span>s every second</span>`;
    else if (r.action.startsWith('add')) ap = `<input type="number" min="1" max="60" value="${r.sec}" data-k="sec"><span>seconds</span>`;
    const cool = r.action==='holdRed' ? '' : `<span class="cool">wait <input type="number" min="1" max="60" value="${r.cool}" data-k="cool"> s before it can happen again</span>`;
    return `<div class="rule${r.on?'':' off'}" data-id="${r.id}">
      <div class="l"><span class="switch"><input type="checkbox" ${r.on?'checked':''} data-k="on" aria-label="Rule on"><span></span></span><span class="tag when">WHEN</span>
        ${sel('trigger', Object.entries(TRIG), r.trigger)}${param}<span>while the light is</span>${sel('when', Object.entries(WHEN), r.when)}
        <button class="del" data-delrule aria-label="Delete rule">×</button></div>
      <div class="l"><span class="tag then">THEN</span>${sel('action', acts, r.action)}${ap}${cool}</div>
      <div class="say">${ruleSentence(r)}</div></div>`; }).join('');
}
const PRESETS = {
  jump:()=>({trigger:'cross', line:'any', when:'R', action:'holdRed', sec:1, cool:3}),
  honk:()=>({trigger:'loud', db:80, when:'R', action:'addRed', sec:3, cool:4}),
  amb:()=>({trigger:'vehicle', label:(S.vClasses.find(c=>/amb|fire|police|emerg/i.test(c.name))||{}).id||'', when:'R', action:'goGreen', cool:10}),
  busy:()=>({trigger:'count', n:3, when:'R', action:'goGreen', cool:15}),
  blank:()=>({trigger:'cross', line:'any', when:'R', action:'addRed', sec:3, cool:3})
};
function renderDataStats(){ $('#dataStats').innerHTML = `Saved now: <b>${S.vClasses.length}</b> vehicles (${S.vSamples.length} photos) · <b>${S.sClasses.length}</b> sounds (${S.sSamples.length} clips) · <b>${S.lines.length}</b> road lines · <b>${S.jSamples.length}</b> line-jump photos · <b>${S.rules.length}</b> rules.`; }

document.addEventListener('input', e => {
  const el=e.target;
  if (el.dataset.set){ let v = el.type==='checkbox' ? el.checked : el.tagName==='SELECT' ? el.value : +el.value; setP(S.settings, el.dataset.set, v); if (el.type==='range'){ paintRange(el); const val=el.parentElement.querySelector('.val'); if (val) val.textContent=(fmt[el.dataset.set]||String)(v); } if (el.dataset.set.startsWith('timing')) renderCycle(); if (el.dataset.set.startsWith('servoDef')) renderGateCards(); markUnsaved(); }
  if (el.dataset.g!==undefined){ const s=S.settings.servos[+el.dataset.g], k=el.dataset.k; s[k] = el.type==='range' ? +el.value : el.value;
    if (el.type==='range'){ paintRange(el); el.previousElementSibling.querySelector('b').textContent=el.value+'°'; const card=el.closest('.gcard'); card.querySelector('.h.o').style.transform=`rotate(${-s.open}deg)`; card.querySelector('.h.c').style.transform=`rotate(${-s.close}deg)`; }
    markUnsaved(); }
});
document.addEventListener('change', e => {
  const el=e.target;
  if (el.dataset.g!==undefined && el.tagName==='SELECT'){ S.settings.servos[+el.dataset.g].mode = el.value; markUnsaved(); }
  if (el.id==='useJudgeSw'){ S.settings.det.useJudge=el.checked; S.settings.det.jumpMode = el.checked ? 'both' : 'zone'; saveSettingsDB(); renderSettings(); toast(el.checked ? 'Live mode will use your Line-jump AI (once it has photos of at least 2 kinds)' : 'Live mode will use the zone watcher', 'ok'); }
  if (el.id==='algoJ'){ S.algo.j=el.value; Brain.j.stale=true; saveMeta(); renderAI(); renderCounts(); }
  if (el.id==='algoV' || el.id==='algoS'){ S.algo[el.id==='algoV'?'v':'s']=el.value; Brain[el.id==='algoV'?'v':'s'].stale=true; saveMeta(); renderAI(); renderCounts(); }
});
['kV','kS','kJ'].forEach(id => $('#'+id).addEventListener('input', e => { const k = id==='kV'?'kv':id==='kS'?'ks':'kj'; S.algo[k]=+e.target.value; $('#'+id+'v').textContent=e.target.value; paintRange(e.target); saveMeta(); renderAI(); }));
let saveT=null;
function markUnsaved(){ clearTimeout(saveT); saveT=setTimeout(saveSettingsDB, 400); $('#setNote').innerHTML = '<b style="color:var(--peach-d)">● Saved in this browser</b> – press the button to send the changes to the ESP32.'; }

/* =====================================================================
   NAV / MODES / STEPS
   ===================================================================== */
/* ---------- landing <-> lab ---------- */
function showApp(){ $('#landing').classList.add('hidden'); $('#appView').classList.remove('hidden'); try{localStorage.setItem('ss-view','lab');}catch(e){} window.scrollTo(0,0); requestAnimationFrame(movePill); renderSignal(false); }
function showLanding(){ $('#appView').classList.add('hidden'); $('#landing').classList.remove('hidden'); try{localStorage.setItem('ss-view','home');}catch(e){} window.scrollTo(0,0); renderResume(); }
function renderResume(){ const n=S.vSamples.length+S.sSamples.length+S.lines.length; $('#resumeBox').classList.toggle('hidden', !n); $('#resumeTxt').textContent = `${S.vSamples.length} photos · ${S.sSamples.length} sound clips · ${S.lines.length} line${S.lines.length===1?'':'s'}`; }
function landingFx(){
  const words=['Train with your own toys','Google MediaPipe tracking','KNN & Neural Networks','ESP32 over Bluetooth LE','Horn-o-meter in decibels','Red-light jumper alerts','Write your own traffic rules','2 servo gates','4-digit countdown'];
  $('#marq').innerHTML = [...words,...words].map(w=>`<span>${w}</span>`).join('');
  $$('.yr').forEach(e=>e.textContent=new Date().getFullYear());
  const L=[[4,'#3D6BFF'],[6,'#8B6CFF'],[3,'#22B573']], X=[60,250,440]; let ln='', nd='';
  const pos=L.map(([n],li)=>Array.from({length:n},(_,i)=>({x:X[li],y:16+(i+.5)*(150/n)})));
  for(let l=0;l<2;l++) pos[l].forEach((a,i)=>pos[l+1].forEach((b,j)=> ln+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${(i+j)%3===0?'#3D6BFF':'#DCE3F5'}" stroke-width="1.6" ${(i+j)%3===0?'stroke-dasharray="6 6" style="animation:dash 1s linear infinite"':''}/>`));
  pos.forEach((col,li)=>col.forEach((p,i)=> nd+=`<circle cx="${p.x}" cy="${p.y}" r="11" fill="${L[li][1]}" style="transform-box:fill-box;transform-origin:center;animation:nod 2.4s ease-in-out ${(li*3+i)*.15}s infinite"/>`));
  $('#heroNet').innerHTML=`<svg viewBox="0 0 500 186">${ln}${nd}<text x="60" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#626B89">1024 numbers</text><text x="250" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#626B89">hidden neurons</text><text x="440" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#626B89">Car / Bus / …</text></svg>`;
  const io = 'IntersectionObserver' in window ? new IntersectionObserver(es=>es.forEach(e=>{ if(e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target);} }),{threshold:.12}) : null;
  $$('.reveal').forEach((el,i)=>{ el.style.transitionDelay=(i%5)*70+'ms'; io ? io.observe(el) : el.classList.add('in'); });
  const top=$('#lTop'); addEventListener('scroll',()=>top.classList.toggle('scrolled', scrollY>10), {passive:true});
}

function setMode(m){
  S.mode=m;
  $$('#modes button').forEach(b=>b.setAttribute('aria-selected', b.dataset.mode===m));
  movePill(); $$('.view').forEach(v=>v.classList.toggle('on', v.id==='v-'+m));
  (m==='live' ? $('#liveSlot') : $('#trainSlot')).append($('#stageWrap'));
  if (m!=='live' && Photo.on) photoStop();
  if (m==='live'){ closeFreeze(); tracks=[]; startCalibration(); } else { Cal.state='idle'; renderCal(); } trainDets=[];
  renderHud(); renderSignal(false);
  if (m==='live' && Brain.v.stale && S.vSamples.length && S.algo.v==='nn') toast('Tip: you added new data – train the AI again for best results.', 'warn');
}
function movePill(){ const b=$('#modes button[aria-selected="true"]'), p=$('#modes .pill'); p.style.width=b.offsetWidth+'px'; p.style.transform=`translateX(${b.offsetLeft-4}px)`; }
function setStep(s){ S.step=s; $$('.steps button').forEach(b=>b.setAttribute('aria-selected', b.dataset.step===s)); $$('.step').forEach(x=>x.classList.toggle('on', x.id==='st-'+s)); if (s!=='line') closeFreeze(); if (s==='brain') renderAI(); if (s==='jump') renderSettings(); }
/* the friendly banner at the top of Training: what is needed, what is optional, what to do next */
function renderGuide(){
  const g=$('#trainGuide'); if (!g) return;
  if (!camFeat()){   // sound-only lab
    g.className='guide ok';
    g.innerHTML=`<span class="gi">🎤</span><div><b>Sound lab: teach the AI traffic sounds.</b><br>Record a <b>Background</b> group plus sounds like <b>Horn</b> or <b>Siren</b>, press <b>Train AI</b>, then go Live and turn the mic on.</div><button class="btn sm pri" data-gonext="live">Go Live →</button>`;
    return;
  }
  const hasLine=S.lines.length>0, stale=(Brain.v.stale && S.vSamples.length>0) || (Brain.s.stale && S.sSamples.length>0) || (Brain.j.stale && S.jSamples.length>0);
  g.className = 'guide ' + (hasLine ? 'ok' : 'start');
  g.innerHTML = !hasLine
    ? `<span class="gi">👋</span><div><b>Start here: mark the stop line on your road.</b><br>That is all Live mode needs to spot red-light jumps. ${sndFeat()?'Vehicles, Sounds and Line jump are':'Vehicles and Line jump are'} optional extras.</div>`
    : `<span class="gi">✅</span><div><b>Stop line saved – you are ready for Live mode!</b>${stale?'<br>You added new photos or sounds: press <b>Train AI</b> so the AI learns them.':'<br>Optional: name your vehicles'+(sndFeat()?' or teach traffic sounds':'')+' for extra rules.'}</div><button class="btn sm pri" data-gonext="live">Go Live →</button>`;
  const ln=$('#lineNext'); if (ln) ln.disabled=!hasLine;
}
function renderCounts(){
  const set=(id,n,show)=>{ const e=$(id); e.textContent=n; e.classList.toggle('show', show); };
  set('#cnt-veh', S.vSamples.length, S.vSamples.length>0); set('#cnt-line', S.lines.length, S.lines.length>0); set('#cnt-snd', S.sSamples.length, S.sSamples.length>0);
  set('#cnt-jump', S.jSamples.length, S.jSamples.length>0);
  renderGuide();
  set('#cnt-brain', '!', (Brain.v.stale && S.vSamples.length>0) || (Brain.s.stale && S.sSamples.length>0) || (Brain.j.stale && S.jSamples.length>0));
  renderAI();
}

/* ripple */
document.addEventListener('pointerdown', e => { const b=e.target.closest('.btn'); if (!b) return; const r=b.getBoundingClientRect(), s=Math.max(r.width,r.height), sp=document.createElement('span'); sp.className='rip'; sp.style.cssText=`width:${s}px;height:${s}px;left:${e.clientX-r.left-s/2}px;top:${e.clientY-r.top-s/2}px`; b.append(sp); setTimeout(()=>sp.remove(), 650); });

/* =====================================================================
   CLICK ACTIONS
   ===================================================================== */
function addClass(kind){
  const inp = $(kind==='v'?'#vName':'#sName'), name = inp.value.trim();
  if (!name){ inp.focus(); toast('Type a name first ✏️'); return; }
  const list = classesOf(kind);
  if (list.some(c=>c.name.toLowerCase()===name.toLowerCase())){ toast('That name already exists', 'warn'); return; }
  list.push({id:uid(), name, color:COLORS[list.length % COLORS.length]}); inp.value=''; saveMeta();
  kind==='v' ? (renderV(), renderTray()) : renderS(); renderCounts();
}
$('#vName').addEventListener('keydown', e=>e.key==='Enter'&&addClass('v'));
$('#sName').addEventListener('keydown', e=>e.key==='Enter'&&addClass('s'));

document.addEventListener('click', async e => {
  const go = e.target.closest('[data-go]'); if (go){ go.dataset.go==='lab' ? showApp() : showLanding(); return; }
  const mb = e.target.closest('#modes button'); if (mb) return setMode(mb.dataset.mode);
  const sb = e.target.closest('.steps button'); if (sb) return setStep(sb.dataset.step);
  const nx = e.target.closest('[data-gonext]'); if (nx){ const to=nx.dataset.gonext; if (to==='live'){ if (!S.lines.length && camFeat()){ toast('Save a stop line first (Step 1)', 'warn'); setStep('line'); return; } setMode('live'); window.scrollTo(0,0); } else { setStep(to); $('#v-train .rightcol')?.scrollTo({top:0,behavior:'smooth'}); } return; }
  const tb = e.target.closest('.stabs button'); if (tb){ $$('.stabs button').forEach(b=>b.setAttribute('aria-selected', b===tb)); $$('.spane').forEach(p=>p.classList.toggle('on', p.id==='sp-'+tb.dataset.st)); return; }
  const cb = e.target.closest('[data-crop]'); if (cb) return openCrop(cb.dataset.crop);
  const tp = e.target.closest('[data-tp]'); if (tp){ const p=S.pending.find(x=>x.id===tp.dataset.tp); if (p){ p.sel=!p.sel; savePending(); renderTray(); } return; }
  const lb = e.target.closest('[data-label]'); if (lb) return labelPending(lb.dataset.label);
  const rb = e.target.closest('[data-rec]'); if (rb) return recordSound(rb.dataset.rec, +rb.dataset.n);
  const pr = e.target.closest('[data-preset]'); if (pr){ const r={id:uid(), on:true, ...PRESETS[pr.dataset.preset]()}; draft.push(r); renderRuleList(); $('#ruleList').lastElementChild?.scrollIntoView({behavior:'smooth',block:'nearest'}); toast('Rule added – check it and press Save'); return; }
  if (e.target.closest('[data-close]')){ e.target.closest('.scrim').classList.remove('on'); return; }
  if (e.target.id==='rulesScrim'){ closeRules(); return; }
  if (e.target.classList.contains('scrim')){ e.target.classList.remove('on'); return; }
  const b = e.target.closest('[data-act]'); if (!b) return;
  const id = b.dataset.id;
  switch (b.dataset.act){
    case 'cam': Cam.on ? camStop() : camStart(); break;
    case 'flip': camFlip(); break;
    case 'mic': Mic.on ? micStop() : micStart(); break;
    case 'addV': addClass('v'); break;
    case 'addS': addClass('s'); break;
    case 'delV': { const c=clsById('v',id); if (!confirm(`Delete “${c.name}” and all its photos?`)) return; S.vClasses=S.vClasses.filter(x=>x.id!==id); S.vSamples.filter(s=>s.cls===id).forEach(s=>DB.del('vehicles',s.id)); S.vSamples=S.vSamples.filter(s=>s.cls!==id); Brain.v.stale=true; saveMeta(); renderV(); renderCounts(); break; }
    case 'capture': if (S.step==='line' && Cam.on && !LineEd.active){ openFreeze(c=>c.drawImage(video,0,0,VW(),VH()), VW(), VH()); break; } capturePhoto(); break;   // on the Road line step the camera button takes the road photo
    case 'fullscreen': { const w=$('#stageWrap'); if (document.fullscreenElement) document.exitFullscreen(); else (w.requestFullscreen||w.webkitRequestFullscreen).call(w); break; }
    case 'phPrev': showPhoto(Photo.i-1); break;
    case 'phNext': showPhoto(Photo.i+1); break;
    case 'phAuto': if (Photo.auto){ clearInterval(Photo.auto); Photo.auto=null; } else Photo.auto=setInterval(()=>showPhoto(Photo.i+1), 3000); renderPhotoBar(); break;
    case 'phStop': photoStop(); break;
    case 'closeTest': $('#testRes-'+b.dataset.k).classList.add('hidden'); break;
    case 'learnBg': if (!detecting()){ toast('Lock the stop line first 🔒'); return; } learnBackground(); break;
    case 'lockLine': lockLine(); break;
    case 'recal': startCalibration(); toast('Calibrating the stop line again…'); break;
    case 'swapSides': swapSides(); break;
    case 'useSaved': S.lines.forEach(l=>{ l._a=l._b=l._tape=null; }); lockLine(); break;
    case 'goLine': setMode('train'); setStep('line'); break;
    case 'noLineGo': if ((S.settings.det.motion || zoneMode()) && SRC===video) bgCapture(video); Cal.state='noline-go'; renderCal(); logEv('▶️ Watching vehicles without a stop line', 'var(--blue)'); break;
    case 'clearBg': S.ignore=[]; DB.kv('ignore', S.ignore); renderIgnore(); toast('Ignored spots forgotten'); break;
    case 'cropUse': { if (Crop.box){ const targets = $('#cropAll').checked ? S.pending.filter(p=>p.sel||p===Crop.p) : [Crop.p]; targets.forEach(p=>p.box={...Crop.box}); } else Crop.p.box=null; savePending(); renderTray(); $('#cropScrim').classList.remove('on'); break; }
    case 'cropClear': Crop.box=null; drawCrop(); break;
    case 'trayAll': { const all = S.pending.every(p=>p.sel); S.pending.forEach(p=>p.sel=!all); savePending(); renderTray(); break; }
    case 'trayDel': S.pending = S.pending.filter(p=>!p.sel); savePending(); renderTray(); break;
    case 'delJS': S.jSamples=S.jSamples.filter(x=>x.id!==id); DB.del('jumps', id); Brain.j.stale=true; renderJ(); renderCounts(); break;
    case 'delVS': S.vSamples=S.vSamples.filter(s=>s.id!==id); DB.del('vehicles', id); Brain.v.stale=true; renderV(); renderCounts(); break;
    case 'delS': { const c=clsById('s',id); if (!confirm(`Delete “${c.name}” and all its clips?`)) return; S.sClasses=S.sClasses.filter(x=>x.id!==id); S.sSamples.filter(s=>s.cls===id).forEach(s=>DB.del('sounds',s.id)); S.sSamples=S.sSamples.filter(s=>s.cls!==id); Brain.s.stale=true; saveMeta(); renderS(); renderCounts(); break; }
    case 'undoS': { const last=[...S.sSamples].reverse().find(s=>s.cls===id); if (last){ S.sSamples=S.sSamples.filter(s=>s!==last); DB.del('sounds', last.id); Brain.s.stale=true; renderS(); renderCounts(); } break; }
    case 'snapRoad': if (!Cam.on){ toast('Turn the camera on first, or upload a road photo 📷'); return; } openFreeze(c=>c.drawImage(video,0,0,VW(),VH()), VW(), VH()); break;
    case 'findLine': { if (!LineEd.active){ toast('Take a road photo first'); return; } const hint=LineEd.pts.length===2?{a:LineEd.pts[0],b:LineEd.pts[1]}:null, look=hint?learnTape(LineEd.snap, hint.a, hint.b):{}; const r=findTape(LineEd.snap, freeze.width, freeze.height, hint, look.pol, look.col); if (r){ LineEd.pts=[r.a,r.b]; drawFreeze(); toast(`✨ Snapped onto the ${r.pol==='color'&&look.col?colorName(look.col.h):POL_NAME[r.pol]} tape`,'ok'); } else toast('Could not find the tape here – your drawn line is kept as it is','warn'); break; }
    case 'clearPts': if (LineEd.active){ LineEd.pts=[]; drawFreeze(); } break;
    case 'cancelLine': closeFreeze(); break;
    case 'saveLine': saveLine(); break;
    case 'delLine': S.lines=S.lines.filter(l=>l.id!==id); DB.del('lines', id); S.rules.forEach(r=>{ if (r.line===id) r.line='any'; }); renderLines(); renderCounts(); break;
    case 'train': trainAll(false); break;
    case 'goR': send('GO,R'); logEv('👆 You switched the light to RED', 'var(--red)'); break;
    case 'goG': send('GO,G'); logEv('👆 You switched the light to GREEN', 'var(--green)'); break;
    case 'pause': send(Sig.paused?'RUN,1':'RUN,0'); break;
    case 'add5': send('ADD,R,5'); if (Sig.state==='R'){ setStat('add', Stats.add+5); logEv('👆 You added 5 s to RED', 'var(--sun)'); } else toast('+5 s works only while the light is red'); break;
    case 'resetStats': ['now','cross','viol','honk','add'].forEach(k=>setStat(k,0)); break;
    case 'clearLog': $('#log').innerHTML=''; break;
    case 'openRules': openRules(); break;
    case 'testO': case 'testC': { const i=+b.dataset.i, s=S.settings.servos[i], a = b.dataset.act==='testO'?s.open:s.close; send(`TST,${i},${a}`); toast(BLE.connected?`Servo ${i+1} → ${a}°`:`Connect the ESP32 to test servo ${i+1} (${a}°)`, BLE.connected?'ok':'warn'); break; }
    case 'resetServo': { const i=+b.dataset.i, d=S.settings.servoDef; Object.assign(S.settings.servos[i], {open:d.open, close:d.close}); renderGateCards(); renderGates(true); markUnsaved(); toast(`Gate ${i+1} reset to ${d.open}° / ${d.close}°`, 'ok'); break; }
    case 'applyServoDef': { const d=S.settings.servoDef; S.settings.servos.forEach(s=>Object.assign(s, {open:d.open, close:d.close})); renderGateCards(); renderGates(true); markUnsaved(); toast(`All gates set to ${d.open}° open / ${d.close}° closed`, 'ok'); break; }
    case 'saveSettings': saveSettingsDB(); pushConfig(true); $('#setNote').textContent = BLE.connected ? '✔ Saved and sent to the ESP32.' : '✔ Saved. Connect the ESP32 to send these settings.'; toast(BLE.connected?'Settings sent to the ESP32 ✔':'Settings saved ✔', 'ok'); renderGates(true); drawMic(); break;
    case 'addRule': draft.push({id:uid(), on:true, trigger:'cross', line:'any', when:'R', action:'holdRed', sec:1, cool:3}); renderRuleList(); $('#ruleList').lastElementChild?.scrollIntoView({behavior:'smooth',block:'nearest'}); break;
    case 'resetRules': draft = defaultRules(); renderRuleList(); toast('Default rules loaded – press Save rules to keep them'); break;
    case 'saveRules': S.rules = draft.map(r=>({...r})); saveSettingsDB(); renderRuleMini(); closeRules(); drawMic(); toast('Rules saved ✔', 'ok'); break;
    case 'closeRules': closeRules(); break;
    case 'export': exportData(); break;
  }
});

$('#ruleList').addEventListener('input', e => { const el=e.target, row=el.closest('.rule'); if (!row || el.type!=='number') return; const r=draft.find(x=>x.id===row.dataset.id); r[el.dataset.k]=+el.value; row.querySelector('.say').innerHTML=ruleSentence(r); });
$('#ruleList').addEventListener('change', e => { const el=e.target, row=el.closest('.rule'); if (!row || el.type==='number') return; const r=draft.find(x=>x.id===row.dataset.id), k=el.dataset.k;
  r[k] = el.type==='checkbox' ? el.checked : el.value;
  if (k==='trigger'){ Object.assign(r, {line:r.line||'any', db:r.db||80, n:r.n||3, label:''}); if (r.trigger!=='cross' && r.action==='holdRed'){ r.action='addRed'; r.sec=3; } }
  if (k==='action'){ if (r.action==='holdRed'){ r.sec=1; r.when='R'; } else if (r.action.startsWith('add') && !(+r.sec)) r.sec=3; }
  renderRuleList(); });
$('#ruleList').addEventListener('click', e => { const d=e.target.closest('[data-delrule]'); if (!d) return; const id=d.closest('.rule').dataset.id; draft=draft.filter(r=>r.id!==id); renderRuleList(); });
function openSettings(tab){ renderSettings(); $('#setNote').textContent='Changes are sent to the ESP32 when you press Save.'; if (tab) $(`.stabs button[data-st="${tab}"]`).click(); $('#setScrim').classList.add('on'); }
$('#setBtn').addEventListener('click', ()=>openSettings());
$('#bleBtn').addEventListener('click', ()=> BLE.connected ? (confirm('Disconnect the ESP32?') && BLE.disconnect()) : BLE.connect());
$('#forgetBtn').addEventListener('click', ()=>$('#cfScrim').classList.add('on'));
$('#forgetBtn2').addEventListener('click', ()=>$('#cfScrim').classList.add('on'));
$('#footSet').addEventListener('click', ()=>openSettings());
$('#cfYes').addEventListener('click', async ()=>{
  await DB.clearAll(); try{ localStorage.removeItem('signalsense'); }catch(e){}
  Object.assign(S, {jSamples:[], ignore:[], pending:[], vClasses:[], vSamples:[], sClasses:[], sSamples:[], lines:[], settings:defaultSettings(), rules:defaultRules(), algo:{v:'nn',s:'nn',j:'nn',kv:3,ks:3,kj:3}});
  Object.values(Brain).forEach(B=>Object.assign(B,{mlp:null,classes:[],acc:null,trained:false,stale:true}));
  $$('.scrim').forEach(s=>s.classList.remove('on')); syncAlgoInputs(); renderAll(); renderResume(); pushConfig(false);
  toast('All data forgotten. Fresh start! ✨', 'ok');
});
document.addEventListener('keydown', e => {
  if (e.code==='Space' && S.mode==='train' && camFeat() && !$('#appView').classList.contains('hidden') && !/INPUT|SELECT|TEXTAREA|BUTTON/.test(document.activeElement.tagName) && !$('.scrim.on')){ e.preventDefault(); capturePhoto(); }
});
document.addEventListener('keydown', e => { if (e.key==='Escape') closeRules(); if (e.key==='Escape') $$('.scrim.on').forEach(s=>s.classList.remove('on')); });

/* export / import */
function exportData(){
  const plain = s => ({...s, vec:Array.from(s.vec, x=>+x.toFixed(5))});
  const data = {app:'SignalSense', version:1, date:new Date().toISOString(), vClasses:S.vClasses, sClasses:S.sClasses, vSamples:S.vSamples.map(plain), sSamples:S.sSamples.map(plain), jSamples:S.jSamples.map(plain), lines:S.lines, settings:S.settings, rules:S.rules.map(({_last,...r})=>r), algo:S.algo};
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'})); a.download=`signalsense-backup-${new Date().toISOString().slice(0,10)}.json`; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href), 2000);
}
$('#importFile').addEventListener('change', async e => {
  const f=e.target.files[0]; e.target.value=''; if (!f) return;
  try{
    const d = JSON.parse(await f.text()); if (d.app!=='SignalSense') throw new Error('not a SignalSense backup');
    await DB.clearAll();
    const fix = s => ({...s, vec:Float32Array.from(s.vec)});
    Object.assign(S, {vClasses:d.vClasses||[], sClasses:d.sClasses||[], vSamples:(d.vSamples||[]).map(fix), sSamples:(d.sSamples||[]).map(fix), jSamples:(d.jSamples||[]).map(fix), lines:d.lines||[], settings:deepMerge(defaultSettings(), d.settings||{}), rules:d.rules||[], algo:{...S.algo, ...(d.algo||{})}});
    for (const s of S.vSamples) await DB.put('vehicles', s); for (const s of S.sSamples) await DB.put('sounds', s); for (const s of S.jSamples) await DB.put('jumps', s); for (const l of S.lines) await DB.put('lines', l);
    saveMeta(); saveSettingsDB(); syncAlgoInputs(); renderAll(); renderSettings(); await trainAll(true); pushConfig(false);
    toast('Backup loaded ✔', 'ok');
  } catch(err){ toast('Could not load backup: '+err.message, 'bad'); }
});

function syncAlgoInputs(){ $('#algoJ').value=algoOf('j'); $('#kJ').value=kOf('j'); $('#kJv').textContent=kOf('j'); paintRange($('#kJ')); $('#algoV').value=S.algo.v; $('#algoS').value=S.algo.s; $('#kV').value=S.algo.kv; $('#kS').value=S.algo.ks; $('#kVv').textContent=S.algo.kv; $('#kSv').textContent=S.algo.ks; paintRange($('#kV')); paintRange($('#kS')); }
function renderAll(){ renderJ(); renderRuleMini(); renderIgnore(); renderTray(); renderV(); renderS(); renderLines(); renderCounts(); renderGates(); renderSignal(false); }

/* =====================================================================
   ADMIN MODE – choose what the lab uses: camera (image recognition), sounds, or both.
   Whatever is switched off is hidden everywhere. (The password only keeps students out of
   the switches – it is checked in this page, so it is not real security.)
   ===================================================================== */
const ADMIN_PASS = '1234';
const camFeat = () => S.settings.features?.camera !== false;
const sndFeat = () => S.settings.features?.sound !== false;
function applyFeatures(quiet){
  const cam=camFeat(), snd=sndFeat();
  document.body.classList.toggle('no-cam', !cam); document.body.classList.toggle('no-snd', !snd);
  if (!cam){ if (Photo.on) photoStop(); if (Cam.on) camStop(); closeFreeze(); }
  if (!snd && Mic.on) micStop();
  // sounds-only lab: the Sound level panel moves to the big left side of Live mode (where the camera was)
  const sc=$('#sndCard'); if (!cam) $('#v-live > .col:not(.rightcol)').append(sc); else $('#gates').closest('.card').after(sc);
  // the open Training step may just have been hidden → show one that is visible
  if ((!cam && ['line','veh','jump'].includes(S.step)) || (!snd && S.step==='snd')) setStep(cam ? 'line' : 'snd');
  send(Cam.on || Photo.on || !cam ? 'SLEEP,0' : 'SLEEP,1');   // no camera in this lab → the signal runs on its own
  renderGuide(); renderAI(); if (S.mode==='live') renderCal();
  $('#featCam').checked=cam; $('#featSnd').checked=snd;
  if (!quiet) logEv(`🔐 Admin: ${cam&&snd?'camera and sounds':cam?'camera only':'sounds only'}`, 'var(--blue)');
}
const Admin = { open:false };
try{ Admin.open = sessionStorage.getItem('ss-admin')==='1'; }catch(e){}
function renderAdmin(){
  $('#adminLogin').classList.toggle('hidden', Admin.open); $('#adminPanel').classList.toggle('hidden', !Admin.open);
  $('#adminLock').classList.toggle('hidden', !Admin.open); $('#adminBtn').classList.toggle('on', Admin.open);
  $('#featCam').checked=camFeat(); $('#featSnd').checked=sndFeat();
}
$('#adminBtn').addEventListener('click', ()=>{ renderAdmin(); $('#adminErr').classList.add('hidden'); $('#adminPass').value=''; $('#adminScrim').classList.add('on'); if (!Admin.open) setTimeout(()=>$('#adminPass').focus(), 60); });
$('#adminLogin').addEventListener('submit', e=>{
  e.preventDefault();
  if ($('#adminPass').value===ADMIN_PASS){ Admin.open=true; try{ sessionStorage.setItem('ss-admin','1'); }catch(err){} renderAdmin(); toast('🔓 Admin mode unlocked', 'ok'); }
  else { $('#adminErr').classList.remove('hidden'); $('#adminPass').select(); }
});
$('#adminLock').addEventListener('click', ()=>{ Admin.open=false; try{ sessionStorage.removeItem('ss-admin'); }catch(err){} renderAdmin(); toast('🔒 Admin mode locked'); });
['featCam','featSnd'].forEach(id=>$('#'+id).addEventListener('change', e=>{
  if (!Admin.open){ renderAdmin(); return; }
  const F=S.settings.features || (S.settings.features={camera:true, sound:true});
  const cam=$('#featCam').checked, snd=$('#featSnd').checked;
  if (!cam && !snd){ e.target.checked=true; toast('At least one must stay on – camera or sounds', 'warn'); return; }
  F.camera=cam; F.sound=snd; saveSettingsDB(); applyFeatures();
  toast(cam&&snd ? 'Camera and sounds are both on' : cam ? 'Camera only – sound parts are hidden' : 'Sounds only – camera parts are hidden', 'ok');
}));

/* =====================================================================
   START
   ===================================================================== */
(async function init(){
  $('#trainSlot').append($('#stageWrap'));
  landingFx();
  let rzT=0; window.addEventListener('resize', ()=>{ cancelAnimationFrame(rzT); rzT=requestAnimationFrame(movePill); }, {passive:true});
  document.addEventListener('visibilitychange', ()=> document.documentElement.classList.toggle('paused', document.hidden)); window.addEventListener('blur', stopHold); document.fonts?.ready.then(movePill);
  await loadAll();
  syncAlgoInputs(); renderAll(); renderResume();
  let view='home'; try{ view=localStorage.getItem('ss-view')||'home'; }catch(e){}
  if (view==='lab' || location.hash==='#lab') showApp();
  Sim.begin(); Sim.handle(camFeat() ? 'SLEEP,1' : 'SLEEP,0');   // camera starts off → signal off (sound-only lab: the signal just runs)
  applyFeatures(true);
  if ([...S.vSamples, ...S.jSamples].some(x=>x.vec && x.vec.length!==1024)) loadMP();   // photos saved without MediaPipe: load it and redo their numbers
  if (S.vSamples.length || S.sSamples.length || S.jSamples.length) trainAll(true);
  logEv('👋 SignalSense started. Signal runs in the simulator until you connect the ESP32.', 'var(--teal)');
  requestAnimationFrame(loop);
})();
