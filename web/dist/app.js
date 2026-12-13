const $=s=>document.querySelector(s),icons={
 pulse:'M1 13h5l4-10 4 18 4-12 2 4h3',
 heart:'M12 21C-8 8 6 -2 12 6C18 -2 32 8 12 21Z',
 cam:'M3 6h12v12H3zM15 10l6-4v12l-6-4',
 play:'M7 4l12 8-12 8z',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
 face:'M2 8V3h5m10 0h5v5M2 16v5h5m10 0h5v-5M8 9v1m8-1v1M8 15q4 4 8 0'}
document.querySelectorAll('i').forEach(i=>i.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[i.dataset.i]+'"/></svg>')
const video=$('video'),frame=document.createElement('canvas'),ctx=frame.getContext('2d',{willReadFrequently:true}),plot=$('canvas').getContext('2d'),start=$('#start'),demo=$('#demo'),dialog=$('dialog'),initial=start.innerHTML,trial=demo.innerHTML
frame.width=480;frame.height=360
let manual=false,region=null
let method='CHROM',mode='',epoch=0,stream,tracker,buffer=[],rows=[],historyLog=[],began,last=-1,previous,interval
const now=()=>performance.now()/1000
function draw(data=[]){
 plot.clearRect(0,0,960,240)
 plot.strokeStyle='#54f2c3';plot.shadowColor='#54f2c399';plot.shadowBlur=8;plot.lineWidth=3;plot.beginPath()
 let p=data.slice(-264,-24),max=Math.max(.00001,...p.map(Math.abs))
 for(let i=0;i<240;i++)plot.lineTo(i*960/239,120-(p[i]||0)*99/max)
 plot.stroke()
}
function reset(message){
 $('#bpm').textContent='––';$('#quality').textContent='No signal';$('#notice').textContent=message;draw()
}
function select(b){
 document.querySelectorAll('.choices button').forEach(c=>c.classList.toggle('on',c===b))
 method=b.textContent
 $('#description').textContent={Green:'Tracks changes in the green channel.',CHROM:'Combines color channels to reduce lighting noise.',POS:'Separates pulse changes from skin brightness.'}[method]
 if(mode){last=-1;update()}
}
document.querySelectorAll('.choices button').forEach(b=>b.onclick=()=>select(b))
select($('.choices .on'));draw()
function update(){
 const t=now()-began
 $('time').textContent=[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':')
 if(mode==='Demo'){
  if(!buffer.length)buffer.push(synthetic(t-13))
  while(buffer.at(-1)[0]<t)buffer.push(synthetic(buffer.at(-1)[0]+1/30))
 }
 if(!buffer.length)return
 while(buffer.length&&buffer[0][0]<t-14)buffer.shift()
 if(!buffer.length||t-buffer.at(-1)[0]>.5){buffer=[];reset('Tracking interrupted');return}
 if(t-last<.45)return
 last=t
 let result=analyze(buffer,method)
 if(!result){reset('Collecting signal · '+Math.max(1,Math.ceil(12-t+buffer[0][0]))+'s remaining');return}
 draw(result.pulse)
 $('#bpm').textContent=result.bpm||'––'
 $('#quality').textContent=mode==='Demo'?'Synthetic':result.bpm?'Signal detected':'Weak signal'
 $('#notice').textContent=mode==='Demo'?'Synthetic demo · Camera off':result.bpm?(manual?'Fixed area · Tap to reposition':'Tracking forehead'):'Stay still and check lighting'
 if(result.bpm)rows.push([t.toFixed(2),result.bpm,method.toLowerCase()])
}
function finish(message='Center your face in the frame'){
 epoch++;clearInterval(interval);manual=false;region=null;video.onclick=null;$('.stage').classList.remove('manual','selected')
 stream?.getTracks().forEach(t=>t.stop());video.srcObject=null
 try{tracker?.close()?.catch(()=>{})}catch{};tracker=null
 if(rows.length)historyLog.unshift({mode,rows,date:new Date().toLocaleTimeString()})
 rows=[];mode='';buffer=[];previous=null;last=-1
 $('.stage').classList.remove('live');$('#state').className='';$('#state').textContent='Camera off'
 $('time').textContent='00:00';start.innerHTML=initial;demo.innerHTML=trial;reset(message)
}
function sample(points,t){
 if(!points){buffer=[];previous=null;reset('No face detected · Look at the camera');return}
 const a=points[10],b=points[9],w=Math.abs(points[297].x-points[67].x)*480*.55,h=(b.y-a.y)*360*.5
 let x=(a.x+b.x)*240,y=(a.y+b.y)*180
 if(w<14||h<5||x<w/2||x+w/2>480||y<h/2||y+h/2>360){buffer=[];reset('Move closer and center your face');return}
 if(previous&&Math.hypot(x-previous.x,y-previous.y)>w*.2){buffer=[];reset('Hold still to resume')}
 previous={x,y}
 takeSample(x,y,w,h,t)
}
function takeSample(x,y,w,h,t){
 let pixels=ctx.getImageData(x-w/2,y-h/2,w,h).data,r=0,g=0,blue=0
 for(let i=0;i<pixels.length;i+=4){r+=pixels[i];g+=pixels[i+1];blue+=pixels[i+2]}
 let count=pixels.length/4
 if(g/count<20||r/count>248){buffer=[];reset('Adjust lighting');return}
 if(buffer.length&&t-buffer.at(-1)[0]>.35)buffer=[]
 buffer.push([t,r/count,g/count,blue/count]);update()
}
async function begin(kind){
 finish();mode=kind;const id=epoch;began=now()
 $('#state').textContent=kind==='Demo'?'Demo mode':'Connecting…';$('#state').className='active'
 if(kind==='Demo'){demo.textContent='Stop demo';update();interval=setInterval(update,100);return}
 start.textContent='Stop camera';reset('Allow camera access to begin')
 try{
  let media=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:'user'},audio:false})
  if(id!==epoch){media.getTracks().forEach(t=>t.stop());return}
  stream=media;video.srcObject=media;await video.play()
  if(id!==epoch)return
  $('.stage').classList.add('live');reset('Loading face tracker…')
  let stamp,mesh
  function fixed(){
   manual=true;buffer=[];$('.stage').classList.add('manual')
   $('#state').textContent='Manual area'
   reset('Tap your forehead in the video and hold still')
   video.onclick=e=>{
    let rect=video.getBoundingClientRect(),scale=Math.max(rect.width/video.videoWidth,rect.height/video.videoHeight)
    let dx=e.clientX-rect.left,dy=e.clientY-rect.top
    let x=480*(.5-(dx-rect.width/2)/(video.videoWidth*scale)),y=360*(.5+(dy-rect.height/2)/(video.videoHeight*scale))
    if(x<16||x>464||y<6||y>354)return
    region={x,y};buffer=[];last=-1;reset('Collecting signal')
    const stage=$('.stage')
    stage.classList.add('selected')
    stage.style.setProperty('--x',dx/rect.width*100+'%')
    stage.style.setProperty('--y',dy/rect.height*100+'%')
    stage.style.setProperty('--w',32*video.videoWidth*scale/480+'px')
    stage.style.setProperty('--h',12*video.videoHeight*scale/360+'px')
   }
  }
  $('#state').textContent='Camera on';began=now()
  if(document.createElement('canvas').getContext('webgl2')&&window.FaceMesh){
   mesh=tracker=new FaceMesh({locateFile:f=>'mesh/'+f})
   mesh.setOptions({maxNumFaces:1,refineLandmarks:false,minDetectionConfidence:.6,minTrackingConfidence:.6})
   mesh.onResults(res=>{if(id===epoch)sample(res.multiFaceLandmarks?.[0],stamp)})
  }else fixed()
  media.getVideoTracks()[0].onended=()=>{if(id===epoch)finish('Camera disconnected')}
  async function tick(){
   if(id!==epoch)return
   try{
    if(media.getVideoTracks()[0].readyState==='ended')return finish('Camera disconnected')
    ctx.drawImage(video,0,0,480,360);stamp=now()-began
    if(manual){
     if(region)takeSample(region.x,region.y,32,12,stamp)
    }else{
     try{await mesh.send({image:frame})}catch(e){if(id===epoch)fixed()}
    }
    if(id===epoch)video.requestVideoFrameCallback?video.requestVideoFrameCallback(tick):requestAnimationFrame(tick)
   }catch(e){console.error(e);if(id===epoch)finish('Tracker unavailable · Try the demo')}
  }
  tick()
 }catch(e){if(id===epoch)finish(e.name==='NotAllowedError'?'Camera blocked · Allow access in browser settings':'Camera unavailable · Try the demo')}
}
start.onclick=()=>mode==='Camera'?finish():begin('Camera')
demo.onclick=()=>mode==='Demo'?finish():begin('Demo')
window.onpagehide=()=>finish()
document.onvisibilitychange=()=>{if(document.hidden&&mode)finish('Session stopped while tab was hidden')}
function show(html){$('article').innerHTML=html;dialog.showModal()}
$('#monitor').onclick=()=>window.scrollTo({top:0,behavior:'smooth'})
$('#about').onclick=$('#info').onclick=()=>show('<h2>How VitalVision works</h2><p>MediaPipe Face Mesh locates your forehead. If automatic tracking is unavailable, tap your forehead to set a fixed area. This mode cannot detect movement or confirm a face is present. VitalVision samples its color over 12 seconds and looks for a repeating pattern between 55 and 150 beats per minute.</p><p>Green uses one channel. CHROM combines normalized colors. POS projects changes away from brightness. Switch methods during a session to compare estimates.</p><p>This browser adaptation uses a windowed frequency scan and a peak strength check. It has no clinical validation. Motion, skin visibility and lighting can give false readings. The demo uses a simulated 72 BPM signal.</p><p>Frames stay on your device. Only timestamped estimates and method names are kept until refresh. Stop a session to download it.</p>')
$('#sessions').onclick=()=>{
 show('<h2>Sessions</h2><p>Completed sessions with estimates are available until you reload this page.</p>'+(historyLog.length?'':'<p>No completed sessions yet. Stop a demo or camera reading to save one.</p>'))
 historyLog.forEach(({mode,rows,date})=>{
 let b=document.createElement('button');b.className='download';b.textContent=mode+' · '+date+' · Download CSV ↓'
 b.onclick=()=>{let a=document.createElement('a');a.download='VitalVision-'+mode+'-'+date.replace(/\W/g,'')+'.csv';a.href=URL.createObjectURL(new Blob(['timestamp_s,bpm,method,source\n'+rows.map(r=>r.join(',')+','+mode).join('\n')],{type:'text/csv'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
 $('article').append(b)
 })
}
