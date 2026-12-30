<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FlexBal · 核内时间线</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#152f41;font:14px system-ui,"Microsoft Yahei",sans-serif;background:#f2f6f9;font-variant-numeric:tabular-nums}main{margin:auto;max-width:2000px}header{background:#122f44;color:white;padding:16px 2%}h1{font-size:22px;margin:0 0 6px}header div{color:#c5d8e4;font-size:13px}section{padding:10px 2%;background:white;box-shadow:0 1px 7px #0a33531a;position:sticky;top:0;z-index:2}.bar{display:flex;align-items:center;gap:7px;flex-wrap:wrap}button,select,a{font:inherit;border:1px solid #ccdbe4;padding:4px 8px;border-radius:6px;background:white;cursor:pointer;color:#244555;text-decoration:none}button:hover,a:hover,button.active{background:#16556f;color:white}#ranks{display:grid;grid-template-columns:repeat(32,1fr);gap:3px;margin-bottom:9px}#ranks button{font:13px Consolas,monospace;padding:5px 0}#legend{font-size:12px;margin:9px 0 4px;gap:12px}#legend i{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}#help{font-size:12px;color:#4d6575;margin:6px 0}canvas{width:100%;display:block}#hover{position:fixed;pointer-events:none;z-index:5;background:#122f44f5;color:#fff;padding:10px 14px;border-radius:7px;line-height:1.55;white-space:pre;max-height:72vh;overflow:hidden;display:none}#scroll{margin:0 2%;background:white}#lanes{cursor:crosshair;touch-action:pan-y}footer{padding:12px 2%;color:#536c7f}strong{color:#08746b}#state{margin-left:auto;font-size:13px}#axis{height:24px}@media(max-width:1070px){#ranks{grid-template-columns:repeat(16,1fr)}.bar{font-size:12px}}
#origin{color:#b1e7e2;font:12px Consolas,monospace;margin-left:auto}
#highlight{max-width:min(335px,75vw)}#state{margin-left:0}#legend{gap:8px 14px}#flex.active{background:#9e4860;border-color:#9e4860}
#axis{touch-action:none}#hover{max-width:98vw;white-space:pre-wrap;word-break:break-word}
#scroll{position:relative}#selection{display:none;pointer-events:none;position:absolute;top:0;bottom:0;background:#4f87da21;border-inline:1px solid #6489c4}
@media(max-width:720px){header{padding-block:10px}section{position:relative}#ranks{grid-template-columns:repeat(8,1fr)}#help{line-height:1.65}#origin{margin-left:0}h1{font-size:18px}}
#roles{margin-top:7px;font-size:12px;gap:6px 13px}#roles button{font-size:12px;padding:3px 7px}
#slots{color:#2b4558}#slots b{color:#006857}#legend button{font-size:12px;padding:3px 6px}
#legend button.active{background:#f0f6fb;color:#122f44;border-color:#507a96}
#ranks button.guest{box-shadow:inset 0 -3px #00897b}
#ranks button.owner{border-top:3px solid #ce4267}
#ranks button.active{outline:2px solid #133a50}
</style>
<main><header><div class="bar"><h1 id="title"></h1><span id="origin"></span></div>
<div>FlexBal · P50corr · EP32 · M4096 · H3584 · F1792 · Top8 · MXFP8</div></header>
<section><div id="ranks"></div><div class="bar"><select id="mode"><option value="all">全部 96 轨</option><option value="cube">AIC</option><option value="vec">AIV</option><option value="v0">AIV0</option><option value="v1">AIV1</option></select>
<select id="highlight"><option value="">全部阶段</option></select>
<select id="wave" aria-label="Wave"></select><select id="expert" aria-label="专家"></select>
<button id="flex" class="active" aria-pressed="true" title="按实际物理槽、阶段和行范围高亮，点击切换普通配色">FlexBal 高亮 · 开</button>
<button id="clear">清除筛选</button></div>
<div id="roles" class="bar"><span id="slots"></span><span id="jump"></span><span id="counts"></span></div>
<div class="bar" style="margin-top:7px"><button id="reset">全程</button><button id="main">只看主核</button>
<button id="tail">末 500 µs</button><button id="undo">返回</button><span id="state"></span></div>
<div class="bar" id="legend"></div>
<div id="help">拖动框选时间段，双击复位。悬停查看行列范围、Wave、对端与标记。各 rank 的时间原点独立，不能直接跨卡相减。<span id="note"></span></div><canvas id="axis"></canvas></section>
<div id="scroll"><canvas id="lanes"></canvas><div id="selection"></div></div><footer id="foot"></footer><div id="hover"></div></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id),D=JSON.parse($('data').textContent),T=$('lanes'),A=$('axis'),H=$('hover');
const direction=D.direction==='forward'?'前向':'反向';
document.title=$('title').textContent=direction+'核内时间线 · '+(D.full?'完整区间':'隐藏等待区间');
$('note').textContent=D.full?'嵌套区间的耗时不能相加。':'已隐藏 WAIT 区间，保留提交与退休打点。耗时为可见片段。';
const col=['#2659ad','#0c9285','#8961be','#df8829','#c04d6e','#59748b','#5f98b9','#aabac7','#7d9142','#8a9eb1'],
      lab=['GMM / dHP','dX','dW','通信 / 副本','梯度归主','共享专家','向量','等待','Planner','其他'];
// Timer task_id is an event ordinal. Only selected families carry an expert slot.
const P=D.placement,fw=D.direction==='forward';
// Keep the raw family intact for comparison with Perfetto. In this capture
// several scopes share a family and only task_flags identifies the operation.
const aliases=fw?{}:{
 AIV_BW_DISPATCH:{0x2053:'AIV_BW_X_REQUANT_FIRST_TILE'},
 AIC_BW_DX:{0x4239:'AIC_BW_DX_COLUMN_READY'},
 AIC_BW_DW1:{0x4250:'AIC_BW_DW1_FIRST_VISIBLE'},
 AIC_BW_DW2:{0x4250:'AIC_BW_DW2_FIRST_VISIBLE'},
 AIV_REPLICA_W1:{0x4722:'AIV_REPLICA_W1_UDMA_RETIRE'},
 AIV_REPLICA_W2:{0x4722:'AIV_REPLICA_W2_UDMA_RETIRE'}
};
function displayName(e){
 const n=D.names[e[2]];
 if(n==='AIV_EARLY_FOLD_PUBLISH'&&(e[9]>>>16)===2)return 'AIV_POST_FENCE_FOLD';
 if(n==='AIC_BW_DX_EARLY_GUEST_COUNT'&&P&&e[3]<P.home)return 'AIC_BW_DX_EARLY_LOCAL_COUNT';
 return aliases[n]?.[e[9]]||n;
}
const roles={
 plan:['规划','#687c19'],weight:['权重搬移','#bd5900'],input:['副本输入 / Replay','#007e90'],
 cube:['副本矩阵计算','#264bcc'],vec:['副本向量计算','#008574'],output:['副本输出返回','#923db3'],
 dx:['副本 dX 返回','#be4085'],dp:['副本 dP 归约 / 返回','#00758f'],part:['副本 dW / 发布','#6035ae'],
 home:['Owner 本地 dW','#a34368'],sum:['梯度归主','#c8224c'],
 mixed:['含副本的混合区间','#826040'],sync:['归主卡返回同步','#4a607c']
};
const guests=r=>P?P.counts[r].flatMap((n,x)=>x>=P.home&&n?[x]:[]):[];
const logical=(r,x)=>x<P.home?r*P.home+x:P.copies[r][x-P.home];
const owners=D.blocks.map(()=>new Map());
if(P)P.counts.forEach((_,r)=>guests(r).forEach(x=>{
 const e=logical(r,x),homes=owners[Math.floor(e/P.home)],slot=e%P.home;
 if(!homes.has(slot))homes.set(slot,[]);
 homes.get(slot).push(r);
}));
function classify(r){
 const sizes=P?.counts[r]||[],offsets=[0];
 for(const n of sizes)offsets.push(offsets.at(-1)+n);
 const guest=x=>P&&x>=P.home&&sizes[x]>0;
 // Dispatch records the entire wave range even for a partial service call.
 // W8A8 dP uses flat physical rows, and writes a dummy expert_id of zero.
 function span(start,size,role){
  const stop=start+size,slots=[];
  if(!Number.isInteger(start)||start<0||!(size>0)||stop>offsets.at(-1))return {};
  for(let x=0;x<sizes.length;x++)
   if(sizes[x]&&offsets[x]<stop&&offsets[x+1]>start)slots.push(x);
  const involved=slots.some(guest),mixed=involved&&!slots.every(guest);
  return {slots,role:involved?(mixed?'mixed':role):null,
   note:fw?'Dispatch 波次范围，单次提交未细分':'按物理行定位的 dP 批次'};
 }
 return ([,,k,x,a,b,,,,flags])=>{
  const n=D.names[k],sec=flags&255;
  if(n==='KERNEL_TIMING')return {};
  if(fw&&!/^AI[CV]_/.test(n))return {role:'plan'};
  if(/^(AIV|AIC)_REPLICA_/.test(n)){
   if(flags===0x4722)return {role:'weight',note:'多对端 W1 请求退休，槽号为占位值'};
   return {role:'weight',slots:guest(x)?[x]:[]};
  }
  if(n.startsWith('AIV_BW_OWNER_'))
   return {role:'sum',slots:/_(DW[12]_SUM|EARLY|ASSIST|POLL_WAIT)$/.test(n)?[x]:[]};
  if(!P)return {};
  if(n==='AIV_DISPATCH')return span(offsets[x]+a,b,'input');
  if(/^AIV_BW_DP_(PRODUCTS_REDUCE|SEND_BATCH)$/.test(n))return span(a,b,'dp');
  if(n==='AIV_BW_DP_EARLY_PAGE'){
   // Four eight-row batches per worker, with 32 workers per page.
   const batches=Array.from({length:b/8},(_,i)=>span(a+256*i,8,'dp'));
   const slots=[...new Set(batches.flatMap(t=>t.slots||[]))];
   return {slots,role:slots.some(guest)?(slots.every(guest)?'dp':'mixed'):null};
  }
  if(n.includes('SHARED')||n.includes('EMPTY_EXPERT')||n.startsWith('AIV_BW_DP_'))return {};
  if(!fw&&/^(AIC|AIV)_PIPELINE_/.test(n)){
   if(sec===8)return {role:'sync',note:'整卡 dX / dP 返回握手'};
   if(![3,4,5,6,9,10,11].includes(sec))return {};
  }
  if(fw&&!/^(AIC_GMM[12]|AIV_SWIGLU|AIV_COMBINE(?:$|_READY)|AIV_PIPELINE_PUBLISH)/.test(n))return {};
  if(!sizes[x])return {};
  const slots=[x];
  const dw=/^AIC_BW_(BORROW_)?DW[12](?:$|_STRIPE)/.test(n);
  if(!guest(x))return {slots,role:dw&&owners[r].has(x)?'home':null};
  if(dw)return {slots,role:'part',note:flags===0x4250?'首块可见标记，非独立传输计时':'副本局部权重梯度'};
  if(n.startsWith('AIC_'))return {slots,role:'cube'};
  if(n==='AIV_BW_DISPATCH'&&flags===0x2053)return {slots,role:'vec'};
  if(n.startsWith('AIV_COMBINE'))return {slots,role:'output'};
  if(/^AIV_BW_(COMBINE|DX_)/.test(n))return {slots,role:'dx'};
  if(/DISPATCH|REPLAY/.test(n))return {slots,role:'input'};
  return {slots,role:'vec'};
 };
}
// RetireDxWindow stores only the first PUT coordinate and accumulated rows.
// A peer's window may contain noncontiguous rows and multiple experts.
function resolveQuiet(row){
 const queues=new Map();
 const traffic=row.filter(e=>/^AIV_BW_(COMBINE_PUT$|DX_QUIET.*WAIT$)/.test(D.names[e[2]]));
 for(const e of traffic.sort((a,b)=>a[0]-b[0])){
  const peer=e[7],pending=queues.get(peer)||[];
  if(D.names[e[2]]==='AIV_BW_COMBINE_PUT'){
   pending.push(e);queues.set(peer,pending);continue;
  }
  queues.delete(peer);
  if(!pending.length||pending.reduce((s,v)=>s+v[5],0)!==e[5]||
     pending[0][3]!==e[3]||pending[0][4]!==e[4]){
   e.meta={note:'无法核实该窗口的全部请求'};continue;
  }
  const slots=[...new Set(pending.map(v=>v[3]))];
  const guests=slots.filter(x=>x>=P.home).length;
  e.meta={slots,role:guests===0?null:guests===slots.length?'dx':'mixed',
   note:pending.map(v=>'槽 '+v[3]+' 行 '+v[4]+'–'+(v[4]+v[5]-1)).join(' / ')};
 }
}
// Timer fields are reused by the kernel for counters, queue IDs and flags.
// Interpret them by family before falling back to matrix coordinates.
function describe(e,range){
 const [,,k,x,a,b,,,,flags,col,n,depth]=e,name=D.names[k];
 const worker=(flags>>>8)&255,value=flags>>>16;
 if(name==='AIV_EARLY_FOLD_PUBLISH')
  return (value===2?'同步后折叠':'提前折叠')+' · '+range('本地 Token',x*256+worker*4,4);
 if(name==='AIC_SHARED_DOWN_PUBLISH')return value===1?'空档执行 Shared Down':'常规执行 Shared Down';
 if(/^AIC_REPLICA_W[12]_WAIT$/.test(name))return '所需权重条带数 '+value;
 if(name==='AIV_COMBINE_READY_WAIT')return '等待行组 '+value+' 就绪';
 if(name==='AIV_COMBINE_QUIET_WAIT')return '已发送波数 '+value+' · 批量退休';
 if(name==='AIV_SWIGLU_GMM1_WAIT')return '循环序号 '+value;
 if(/^AIC_GMM[12]_FIX_PUBLISH$/.test(name))return '本次退休 '+value+' 块 · '+range('记录范围',a,b);
 if(/_PIPELINE_(WAIT|PUBLISH)$/.test(name)&&!fw){
  const sections=['G1_SEQUENCE','ACTIVATION_DONE','G2_SEQUENCE','DB_SEQUENCE','DZ_DONE',
   'DX_SEQUENCE','WGRAD_READY','DW_DONE','DX_DP_RETURNED','DISPATCH_ROW_READY',
   'DISPATCH_EXPERT_DONE','D_WGRAD_READY','SHARED_CUBE','SHARED_VECTOR','REPLAY_READY','SOURCE_PEERS_READY'];
  return (sections[flags&255]||'标志 '+(flags&255))+' · worker '+worker+' · 标志值 '+value;
 }
 if(/^AIV_REPLICA_/.test(name)&&[0x4711,0x4712,0x4721,0x4722].includes(flags))
  return 'QP '+col+(flags===0x4722?' · 批量退休':' · '+range('权重行',a,b));
 if(/^AIV_BW_DX_QUIET/.test(name))return '本窗口退休 '+b+' 行 · 退休前在途 '+depth+' 行';
 if(name==='AIV_BW_DP_EARLY_PAGE')
  return '本核物理行 '+Array.from({length:b/8},(_,i)=>(a+i*256)+'–'+(a+i*256+7)).join(' / ');
 if(name==='AIV_BW_DP_INPUT_WAIT')return '总接收行数 '+b+' · 等待末专家 DZ_DONE';
 if(name==='AIV_BW_OWNER_POLL_WAIT')return '待处理队列 '+b;
 if(name==='AIV_BW_OWNER_HANDOFF_WAIT')return '协作交接 worker '+a;
 if(name==='AIV_BW_EMPTY_EXPERT_RETIRE')return '空槽完成标志';
 if(name==='AIC_BW_DX_EARLY_GUEST_COUNT')return '提前执行 dX 任务数 '+b;
 if(name==='AIV_REPLICA_W1'&&flags===0x4278)return range('W1ᵀ 分块搬运行',a,b)+' · 含权重和 scale';
 if(name==='AIC_BW_BORROW_SHARED'||name==='AIC_BW_SHARED_MX_GRAD')return '共享梯度任务 '+a;
 if(name==='AIV_BW_DISPATCH'&&flags===0x2053)return range('X 重量化首块范围',a,b)+' · 特征起点 '+col;
 const extra={AIV_BW_DX_LOOKAHEAD:'向前查找距离',AIV_BW_NEXT_REPLAY_SUBMIT:'预取访问距离',
              AIV_BW_DZ_ROW_READY:'dZ Feature 条带数',AIV_BW_HP_STRIPE_READY:'Hp 目标行数',
              AIV_BW_DZ_TOKEN_READY:'dZ Token 目标行数'}[name];
 return [range(name.startsWith('AIV_BW_DP_')?'物理行':'行',a,b),range('列',col,n),
         depth>0?(extra||'K')+' '+depth:''].filter(Boolean).join('　');
}
const valid=n=>Number.isInteger(n)&&n>=0&&n<0xffffffff;
function fill(id,label,vals){
 const box=$(id),prev=box.value;box.replaceChildren(new Option('全部'+label,''));
 for(const v of [...vals].sort((a,b)=>a-b))box.add(new Option(label+' '+v,String(v)));
 if(prev!==''&&vals.has(Number(prev)))box.value=prev;
 box.disabled=!vals.size;
}
const category=D.names.map(n=>/WAIT/.test(n)?7:/OWNER_DW/.test(n)?4:/SHARED/.test(n)?5:/PUT|DISPATCH|COMBINE|REPLICA|OWNER|SEND|REDISPATCH/.test(n)?3:/^AIC.*DX/.test(n)?1:/^AIC.*DW/.test(n)?2:/GMM|AIC.*DHP/.test(n)?0:/^AIV/.test(n)?6:/^AIC/.test(n)?9:8);
let rank,raw,vis,from,to,left=102,scale,end,st,stop,drag=null,seq=0,hist=[],step=23,flex=true,focusRole='';
function legend(){
 const box=$('legend');box.replaceChildren();
 if(!flex){box.innerHTML=lab.map((l,i)=>'<span><i style="background:'+col[i]+'"></i>'+l+'</span>').join('');return}
 const available=new Set();
 for(const row of raw)for(const e of row)if(e.meta.role)available.add(e.meta.role);
 if(!available.has(focusRole))focusRole='';
 for(const [role,[label,color]] of Object.entries(roles)){
  if(!available.has(role))continue;
  const b=document.createElement('button');b.classList.toggle('active',focusRole===role);
  b.innerHTML='<i style="background:'+color+'"></i>'+label;b.title='点击单独高亮，再点恢复';
  b.onclick=()=>{focusRole=focusRole===role?'':role;legend();draw()};box.append(b);
 }
 box.append('浅灰为其他任务 · 点击图例聚焦');
}
const us=t=>(t/1000).toFixed(3), lane=id=>'G'+String(Math.floor(id/3)).padStart(2,'0')+' '+['AIC','AIV0','AIV1'][id%3];
for(let i=0;i<D.blocks.length;i++){
 const b=document.createElement('button');b.textContent='R'+i;
 b.classList.toggle('guest',!!guests(i).length);b.classList.toggle('owner',!!owners[i].size);
 b.title='R'+i+' · 副本 '+guests(i).length+' · 归主专家 '+owners[i].size;
 b.onclick=()=>load(i).catch(fail);$('ranks').appendChild(b)
}
function fail(error){$('state').textContent='轨迹加载失败 · '+error.message}
async function load(i){
 const stamp=++seq,b=Uint8Array.from(atob(D.blocks[i]),c=>c.charCodeAt(0));
 $('state').textContent='正在载入 R'+i+'…';
 const stream=new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'));
 const arr=await new Response(stream).json();
 if(stamp!==seq)return;
 rank=i;raw=arr;hist=[];end=0;st=Infinity;stop=0;let n=0;
 const waves=new Set(),experts=new Set(),stages=new Set();
 const classifyHere=classify(i);
 for(const row of arr)for(const ev of row){
  const [s,v,k,x,,,w]=ev;
  ev.meta=classifyHere(ev);
  if(D.names[k]!=='KERNEL_TIMING')stages.add(displayName(ev));
  end=Math.max(end,s+v);n++;
  if(D.names[k]==='KERNEL_TIMING'){st=Math.min(s,st);stop=Math.max(stop,s+v)}
  if(valid(w))waves.add(w);
  if(P){for(const slot of ev.meta.slots||[])experts.add(slot)}
  else if(valid(x))experts.add(x);
 }
 if(P&&!fw&&D.full)for(const row of arr)resolveQuiet(row);
 end=Math.max(end,1);
 if(!stop){stop=end;st=0}
 const stage=$('highlight'),previous=stage.value;
 stage.replaceChildren(new Option('全部阶段',''));
 for(const name of [...stages].sort())stage.add(new Option(name,name));
 if(stages.has(previous))stage.value=previous;
 fill('wave','Wave',waves);fill('expert',P?'物理槽':'专家',experts);
 if(P)for(const option of $('expert').options)if(option.value!==''){
  const x=Number(option.value);option.textContent='槽 '+x+' · E'+logical(i,x)+(x>=P.home?' 副本':' 本地');
 }
 const jump=$('jump');jump.replaceChildren();
 $('slots').textContent=P?'下绿线承接副本 · 上红线负责归主':'未提供物理分配，仅标注显式事件';
 const link=(r,label)=>{
  const b=document.createElement('button');b.textContent=label+' ↗';
  b.onclick=()=>{$('clear').click();toggleFlex(true);load(r).catch(fail)};jump.append(b);
 };
 if(P){
  for(const x of guests(i)){
   const e=logical(i,x),r=Math.floor(e/P.home);
   link(r,'槽 '+x+' · E'+e+' 副本 '+sizesText(i,x)+' 行 → R'+r+' 归主');
  }
  for(const [x,peers] of owners[i])for(const peer of peers)
   link(peer,'本地 E'+logical(i,x)+' ← R'+peer+' 副本');
  if(!guests(i).length)jump.prepend('本卡无副本计算　');
 }
 legend();
 $('origin').textContent='R'+i+' · 本地时间原点 '+D.origins[i]+' ns';
 $('foot').textContent='R'+i+' 共 '+n.toLocaleString()+' 个区间，'+D.blocks.length+' 卡合计 '+D.n.toLocaleString()+' 个区间。'+
 (P?'物理分配 '+P.digest.slice(0,12)+' · 同色区间表示关联任务，包含混合窗口，不能累加为额外开销。':'')+
 (fw?'Dispatch 按整波标记。':'dX / dP 返回源卡，副本 dW 由 Owner 读取并累加。SUM 含读取与归约，未独立计时的传输不另画。');
 Array.from($('ranks').children).forEach((b,j)=>b.classList.toggle('active',i===j));from=0;to=end;draw()
}
const sizesText=(r,x)=>P.counts[r][x].toLocaleString();
const inSlot=(ev,slot)=>slot===''||(P?ev.meta.slots?.includes(Number(slot)):ev[3]===Number(slot));
const highlighted=ev=>(!$('highlight').value||displayName(ev)===$('highlight').value)&&
 (!flex||!!ev.meta.role&&(!focusRole||focusRole===ev.meta.role));
function setup(c,h){const w=c.clientWidth,ratio=Math.min(2,devicePixelRatio||1);c.width=w*ratio;c.height=h*ratio;c.style.height=h+'px';let g=c.getContext('2d');g.scale(ratio,ratio);g.font='12px Consolas, monospace';return g}
function draw(){if(!raw)return;H.style.display='none';let m=$('mode').value,f=$('highlight').value;
 const wave=$('wave').value,expert=$('expert').value,emphasize=flex||!!f;
 vis=raw.map((_,i)=>i).filter(i=>m==='all'||(m==='cube'?i%3===0:m==='vec'?i%3!==0:m==='v0'?i%3===1:i%3===2));
 const g=setup(T,vis.length*step),a=setup(A,24),w=T.clientWidth,z=w-left-12;
 scale=z/(to-from);let cnt=Math.max(2,Math.floor(z/119));a.fillStyle='#254358';a.fillText('R'+rank+'  /  µs',6,17);
 for(let i=0;i<=cnt;i++){let x=left+i*z/cnt;a.textAlign=i===cnt?'right':i===0?'left':'center';a.fillText(us(from+i*(to-from)/cnt),x,17)}
 let matches=0,totals=[0,0,0];
 vis.forEach((id,j)=>{
  let y=j*step;
  g.fillStyle=Math.floor(id/3)%2?'#f1f6fa':'#fafcfd';g.fillRect(0,y,w,step-1);
  g.fillStyle='#2e455b';g.fillText(lane(id),7,y+15);
  g.fillStyle='#dbe4ec';for(let i=0;i<=cnt;i++)g.fillRect(left+i*z/cnt,y,1,step);
  for(let pass=0;pass<(emphasize?2:1);pass++)for(const ev of raw[id]){
   const [s,v,k,x,,,waveId]=ev;
   const name=displayName(ev);
   if(s>=to||s+v<=from||name==='KERNEL_TIMING'||(wave!==''&&waveId!==Number(wave))||
      !inSlot(ev,expert))continue;
   const hit=highlighted(ev);
   if(emphasize&&Number(hit)!==pass)continue;
   if(hit){matches++;totals[id%3]++}
   g.fillStyle=!hit?'#dce5ed':flex?roles[ev.meta.role][1]:col[name==='AIV_BW_X_REQUANT_FIRST_TILE'?6:category[k]];
   const start=left+scale*(Math.max(s,from)-from),len=Math.max(flex&&hit?1.25:.6,scale*(Math.min(s+v,to)-Math.max(s,from)));
   if(hit&&flex&&category[k]===7)g.globalAlpha=.55;
   g.fillRect(start,y+2,len,step-5);
   g.globalAlpha=1;
   if(hit&&len>name.length*7.3+10){
    g.fillStyle=category[k]===7?'#152f41':'white';g.fillText(name,start+4,y+15)
   }
  }
 });
 $('state').innerHTML='<strong>R'+rank+'</strong>　主核 '+us(stop-st)+' µs　视窗 '+us(to-from)+' µs　匹配 '+matches.toLocaleString()+' 段';
 $('counts').textContent=flex?'高亮段数　'+totals.map((v,i)=>['AIC','AIV0','AIV1'][i]+' '+v.toLocaleString()).join('　'):'';
 $('undo').disabled=!hist.length;
}
function zoom(a,b){if(b-a<10)return;hist.push([from,to]);from=a;to=b;draw()}
$('reset').onclick=()=>zoom(0,end);$('main').onclick=()=>zoom(st,stop);$('tail').onclick=()=>zoom(Math.max(st,stop-500000),stop);
$('undo').onclick=()=>{if(hist.length){[from,to]=hist.pop();draw()}};
$('mode').onchange=$('highlight').onchange=$('wave').onchange=$('expert').onchange=draw;
function toggleFlex(value){flex=value;focusRole='';$('flex').classList.toggle('active',value);$('flex').setAttribute('aria-pressed',String(value));$('flex').textContent='FlexBal 高亮 · '+(value?'开':'关');legend();draw()}
$('flex').onclick=()=>toggleFlex(!flex);
$('clear').onclick=()=>{for(const key of ['highlight','wave','expert'])$(key).value='';toggleFlex(false)};
T.ondblclick=$('reset').onclick;
const coord=x=>Math.min(to,Math.max(from,from+(x-left)/scale));
T.onpointerdown=e=>{if(e.button===0&&e.offsetX>left){drag=coord(e.offsetX);T.setPointerCapture(e.pointerId)}};
T.onpointerup=e=>{if(drag===null)return;let u=coord(e.offsetX);if(Math.abs(drag-u)*scale>5)zoom(Math.min(drag,u),Math.max(drag,u));drag=null;$('selection').style.display='none';H.style.display='none'};
T.onpointercancel=()=>{drag=null;$('selection').style.display='none'};T.onpointerleave=()=>H.style.display='none';
T.onpointermove=e=>{
 let id=vis[Math.floor(e.offsetY/step)],u=coord(e.offsetX);if(id===undefined||e.offsetX<left)return H.style.display='none';
 if(drag!==null){
  Object.assign($('selection').style,{display:'block',left:(left+(Math.min(u,drag)-from)*scale)+'px',width:Math.abs(u-drag)*scale+'px'});
 }
 const wave=$('wave').value,expert=$('expert').value;
 const ev=raw[id].filter(v=>v[0]<=u&&v[0]+v[1]>u&&D.names[v[2]]!=='KERNEL_TIMING'&&
     (wave===''||v[6]===Number(wave))&&inSlot(v,expert)).sort((a,b)=>Number(highlighted(b))-Number(highlighted(a))||a[1]-b[1]);
 const field=(name,v)=>valid(v)?name+' '+v:'';
 const range=(name,start,count)=>valid(start)&&count>0?name+' '+start+'–'+(start+count-1):'';
 const rows=ev.map(item=>{
  const [s,v,k,x,a,b,w,p,l,flags,col,n,depth]=item,{role,slots,note}=item.meta;
  return [
  role?'◆ '+roles[role][0]+(D.names[k].endsWith('WAIT')?' · 等待':''):'',
  displayName(item)+'   '+us(v)+' µs',us(s)+' → '+us(s+v)+' µs',
  displayName(item)!==D.names[k]?'原始事件 '+D.names[k]:'',
  P&&slots?.map(slot=>{
   const e=logical(rank,slot),r=Math.floor(e/P.home);
   return '物理槽 '+slot+' · E'+e+(r===rank?' 本地':' 副本 · Owner R'+r);
  }).join('\n'),
  note,
  [field('原始 expert_id',x),field('Wave',w),field('Peer',p),field('task_id',l)].filter(Boolean).join('　'),
  describe(item,range),
  valid(flags)?'flags 0x'+flags.toString(16).padStart(8,'0'):''
 ].filter(Boolean).join('\n')});
 H.textContent=drag!==null?'框选 '+us(Math.abs(drag-u))+' µs':'R'+rank+'　'+lane(id)+'　'+us(u)+' µs\n'+(rows.join('\n\n')||'无区间记录');
 H.style.display='block';H.style.left=Math.max(0,Math.min(innerWidth-H.offsetWidth-6,e.clientX+14))+'px';H.style.top=Math.max(0,Math.min(innerHeight-H.offsetHeight-6,e.clientY+16))+'px';
};
const bestRank=D.blocks.reduce((best,_,i)=>{
 const extra=guests(i).length-guests(best).length;
 return extra>0||(!extra&&guestRows(i)>guestRows(best))?i:best;
},0);
function guestRows(i){return guests(i).reduce((s,x)=>s+P.counts[i][x],0)}
const selected=location.hash.match(/^#R(\d+)$/i);
window.onresize=draw;load(selected&&Number(selected[1])<D.blocks.length?Number(selected[1]):bestRank).catch(fail)
</script></html>
