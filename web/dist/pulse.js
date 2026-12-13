function analyze(samples,method){
 const n=360, start=samples.at(-1)[0]- (n-1)/30
 if(samples[0][0]>start)return null
 let j=1, rgb=[]
 for(let i=0;i<n;i++){
  let t=start+i/30
  while(j<samples.length-1&&samples[j][0]<t)j++
  let a=samples[j-1],b=samples[j],gap=b[0]-a[0]
  if(gap>.35||gap<=0)return null
  rgb.push([1,2,3].map(k=>a[k]+(b[k]-a[k])*(t-a[0])/gap))
 }
 let pulse=Array(n).fill(0),mean=x=>x.reduce((a,b)=>a+b,0)/x.length
 for(let i=0;i<=n-48;i+=1){
  let rows=rgb.slice(i,i+48),m=[0,1,2].map(k=>mean(rows.map(r=>r[k])))
  if(Math.min(...m)<10||Math.max(...m)>249)return null
  let x=[],y=[]
  for(let row of rows){
   let [r,g,b]=row.map((v,k)=>v/m[k]-1)
   x.push(method==='Green'?g:method==='POS'?g-b:3*r-2*g)
   y.push(method==='POS'?g+b-2*r:1.5*r+g-1.5*b)
  }
  let energy=a=>a.reduce((s,v)=>s+v*v,0)
  let alpha=method==='Green'?0:(method==='POS'?1:-1)*Math.sqrt(energy(x)/(energy(y)||1))
  x.forEach((v,k)=>pulse[i+k]+=(v+alpha*y[k])/48)
 }
 let spectrum=[]
 for(let bpm=55;bpm<=150;bpm++){
  let s=0,c=0
  pulse.forEach((v,i)=>{
   let ang=Math.PI*i*bpm/900,h=v*(.5-.5*Math.cos(2*Math.PI*i/(n-1)))
   s+=Math.sin(ang)*h;c+=Math.cos(ang)*h
  })
  spectrum.push(s*s+c*c)
 }
 let peak=Math.max(...spectrum),idx=spectrum.indexOf(peak)
 let ratio=peak/(mean(spectrum.filter((_,i)=>Math.abs(i-idx)>7))||1)
 return {bpm:peak>.0001&&ratio>=10?55+idx:null,ratio,pulse}
}
function synthetic(t){
 let p=Math.sin(t*2*Math.PI*1.2)+.16*Math.sin(t*2*Math.PI*2.4),d=.002*Math.cos(t*2.7)
 return [t,170*(1+d+.003*p),126*(1+d+.012*p),106*(1+d+.002*p)]
}
if(typeof module!=='undefined')module.exports={analyze,synthetic}
