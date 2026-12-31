const $=id=>document.getElementById(id);
let task='segment',busy=false,lastResult=null,sourceURL;
const workerCode=`
import {pipeline,env} from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';
env.allowLocalModels=false;
env.backends.onnx.wasm.numThreads=1;
let pipe,active;
self.onmessage=async ({data})=>{try{
 if(active!==data.task){if(pipe)await pipe.dispose();pipe=null;active=null;
 const config={classify:['image-classification','Xenova/vit-base-patch16-224'],detect:['object-detection','Xenova/detr-resnet-50'],segment:['image-segmentation','Xenova/segformer-b0-finetuned-ade-512-512']}[data.task];
 pipe=await pipeline(...config,{quantized:true,progress_callback:p=>{if(p.status==='progress')postMessage({progress:'Loading '+p.file+' · '+Math.round(p.progress)+'%'});}});active=data.task;}
 postMessage({progress:'Model ready · analyzing on your device…'});
 const output=await pipe(data.image,data.task==='classify'?{topk:5}:data.task==='detect'?{threshold:data.threshold,percentage:true}:{threshold:0.5});
 postMessage({output:output.map(p=>({...p,mask:p.mask?{data:p.mask.data,width:p.mask.width,height:p.mask.height,channels:p.mask.channels}:undefined}))});
}catch(e){postMessage({error:e.message});}};
`;
const worker=new Worker(URL.createObjectURL(new Blob([workerCode],{type:'text/javascript'})),{type:'module'});
let resolveWork,rejectWork;
worker.onmessage=({data})=>{if(data.progress){$('status').textContent=data.progress;return;}if(data.error)rejectWork?.(new Error(data.error));else resolveWork?.(data.output);};
worker.onerror=e=>rejectWork?.(new Error(e.message||'Model worker could not load. Check your internet connection and reload.'));
const infer=data=>new Promise((resolve,reject)=>{resolveWork=resolve;rejectWork=reject;worker.postMessage(data);});
const initialPreview=$('resultempty').cloneNode(true);
function clear(){
  lastResult=null;
  $('results').hidden=true;
  $('result').hidden=true;
  // Drop large data URLs and the old labels when the inputs no longer match.
  $('result').removeAttribute('src');
  $('download').removeAttribute('href');
  $('maskdownload').removeAttribute('href');
  $('maskdownload').hidden=true;
  $('predictions').replaceChildren();
  $('resultempty').replaceChildren(...initialPreview.cloneNode(true).childNodes);
  $('resultempty').hidden=false;
  $('status').textContent='Ready · runs on your device';
}
$('segoptions').addEventListener('change',clear);
async function loadImage(file){if(!file||file.size>12*1024*1024)throw new Error('Choose an image smaller than 12 MB.');if(!['image/jpeg','image/png','image/webp'].includes(file.type))throw new Error('Choose JPG, PNG or WebP.');const url=URL.createObjectURL(file);try{const im=new Image();im.src=url;await im.decode();if(im.width*im.height>25000000)throw new Error('Maximum image size is 25 megapixels.');return im;}finally{URL.revokeObjectURL(url);}}
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c;}
$('image').onchange=()=>{clear();if(sourceURL)URL.revokeObjectURL(sourceURL);const f=$('image').files[0];$('filename').textContent=f?.name||'No image selected';$('original').hidden=!f;$('originalempty').hidden=!!f;if(f){sourceURL=URL.createObjectURL(f);$('original').src=sourceURL;}};
for(const b of document.querySelectorAll('[data-task]'))b.onclick=()=>{if(busy)return;task=b.dataset.task;clear();document.querySelectorAll('[data-task]').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});$('segoptions').hidden=task!=='segment';$('thresholdlabel').hidden=task!=='detect';};
$('effect').onchange=()=>{$('colorlabel').hidden=$('effect').value!=='color';$('bglabel').hidden=$('effect').value!=='replace';};
for(const el of document.querySelectorAll('#segoptions input,#segoptions select'))el.addEventListener('change',clear);
$('threshold').oninput=()=>{$('thresholdvalue').textContent=Math.round($('threshold').value*100)+'%';clear();};
$('drop').ondragover=e=>e.preventDefault();$('drop').ondrop=e=>{e.preventDefault();if(!busy){$('image').files=e.dataTransfer.files;$('image').onchange();}};
const subjects=new Set('animal,minibike,van,truck,airplane,bus,boat,person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(','));
const presets={person:['person'],pets:['animal','cat','dog'],animals:['animal','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe'],vehicles:['bicycle','car','motorcycle','airplane','bus','train','truck','boat']};
$('form').onsubmit=async e=>{e.preventDefault();if(busy)return;clear();busy=true;const form=new FormData($('form'));document.querySelectorAll('button,input,select').forEach(x=>x.disabled=true);const start=performance.now();try{
 const image=await loadImage(form.get('image'));const scale=Math.min(1,768/Math.max(image.width,image.height));const c=canvas(Math.round(image.width*scale),Math.round(image.height*scale)),ctx=c.getContext('2d');ctx.drawImage(image,0,0,c.width,c.height);
 const original=c.toDataURL('image/png');let background;if(task==='segment'&&form.get('effect')==='replace')background=await loadImage(form.get('background'));
 $('status').textContent='Loading model… first use can take several minutes.';
 const output=await infer({task,image:original,threshold:Number(form.get('threshold'))});let maskURL;
 if(task==='detect'){ctx.lineWidth=3;ctx.font='14px sans-serif';for(const p of output){const b=p.box,x=b.xmin*c.width,y=b.ymin*c.height,w=(b.xmax-b.xmin)*c.width,h=(b.ymax-b.ymin)*c.height;ctx.strokeStyle='#00b879';ctx.strokeRect(x,y,w,h);const label=p.label+' '+Math.round(p.score*100)+'%';ctx.fillStyle='#173d2d';ctx.fillRect(x,Math.max(0,y-20),ctx.measureText(label).width+12,20);ctx.fillStyle='white';ctx.fillText(label,x+5,Math.max(15,y-5));}}
 if(task==='segment'){const preset=form.get('preset'),kept=output.filter(p=>preset==='all'?subjects.has(p.label):presets[preset].includes(p.label));const mask=canvas(c.width,c.height),mctx=mask.getContext('2d');for(const p of kept){const m=p.mask,tmp=canvas(m.width,m.height),tc=tmp.getContext('2d'),pixels=tc.createImageData(m.width,m.height);for(let i=0;i<m.width*m.height;i++){pixels.data[i*4]=255;pixels.data[i*4+1]=255;pixels.data[i*4+2]=255;pixels.data[i*4+3]=m.data[i*(m.channels||1)];}tc.putImageData(pixels,0,0);mctx.drawImage(tmp,0,0,c.width,c.height);}maskURL=mask.toDataURL();ctx.globalCompositeOperation='destination-in';ctx.drawImage(mask,0,0);ctx.globalCompositeOperation='destination-over';const effect=form.get('effect');if(effect==='color'){ctx.fillStyle=form.get('color');ctx.fillRect(0,0,c.width,c.height);}if(effect==='blur'){ctx.filter='blur(18px)';ctx.drawImage(image,-24,-24,c.width+48,c.height+48);ctx.filter='none';}if(effect==='replace'){const r=Math.max(c.width/background.width,c.height/background.height);ctx.drawImage(background,(c.width-background.width*r)/2,(c.height-background.height*r)/2,background.width*r,background.height*r);}ctx.globalCompositeOperation='source-over';if(!kept.length)$('status').textContent='No supported foreground detected.';}
 if(task==='detect' && !output.length){
   $('resultempty').textContent='No objects found above '+Math.round(Number(form.get('threshold'))*100)+'% confidence. Detect looks for categories such as people, cars and animals. Buildings and skylines are outside its categories.';
   $('status').textContent='No objects detected';
   return;
 }
 const result=c.toDataURL();$('result').src=result;$('result').hidden=false;$('resultempty').hidden=true;$('results').hidden=false;$('download').href=result;$('maskdownload').hidden=!maskURL;if(maskURL)$('maskdownload').href=maskURL;
 $('predictions').replaceChildren();for(const p of output){const row=document.createElement('div');row.className='prediction';const name=document.createElement('span');name.textContent=p.label;const val=document.createElement('span');val.textContent=p.score==null?'Segment':(p.score*100).toFixed(1)+'%';row.append(name,val);$('predictions').append(row);}
 lastResult={task,size:[c.width,c.height],model_source:'Pretrained Transformers.js browser model',predictions:output.map(({mask,...p})=>p)};$('note').textContent='Pretrained browser models. Confidence is not accuracy. Segmentation keeps supported subjects; photos stay on your device.';$('status').textContent='Complete · '+((performance.now()-start)/1000).toFixed(1)+'s';
 }catch(err){$('status').textContent='Could not analyze: '+err.message;}finally{busy=false;document.querySelectorAll('button,input,select').forEach(x=>x.disabled=false);}};
$('jsondownload').onclick=()=>{if(!lastResult)return;const url=URL.createObjectURL(new Blob([JSON.stringify(lastResult,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='vision-results.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('status').textContent='Ready · runs on your device';
