const {analyze,synthetic}=require('./dist/pulse.js'),assert=require('node:assert/strict')
for(const method of ['Green','CHROM','POS']){
 for(const rate of [58,72,90,118,145]){
  let a=Array.from({length:360},(_,i)=>{
   let t=i/26+.003*Math.sin(i),row=synthetic(t*rate/72)
   row[0]=t;return row
  })
  assert.equal(analyze(a,method).bpm,rate)
  assert.equal(analyze(a.slice(0,120),method),null)
  a.splice(100,20);assert.equal(analyze(a,method),null)
 }
 assert.equal(analyze(Array.from({length:400},(_,i)=>[i/30,150,120,100]),method).bpm,null)
}
console.log('48 assertions passed')
