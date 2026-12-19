'use strict';
const $ = id => document.getElementById(id);
const R = window.REPORT;
const final = R.choice + '_full';
const ids = R.ids;
const M = {T:'T · 团队重建',H:'H · R3 分层',TB40:'团队缩放 B40',TQ40:'团队缩放 Q40'};
const labels = {seed:'仅换初值',cue:'仅定向修正',axis:'仅肩轴',noaxis:'去肩轴',full:'完整',more:'仅续算',
  try_arms:'双臂初值',try_firm:'顺序初值',try_cue:'定向修正',try_more:'续算候选',try_axis:'肩轴候选'};
for(const p of ['B40','Q40']){
  M[p] = p+' · 固定';
  for(const [tag,t] of Object.entries(labels)) M[p+'_'+tag] = p+' · '+t;
}
const group = {single:'单条录制',unspecified:'未分组',ordinary:'普通动作',contact:'接触',branch:'分支',fast:'快速动作',speed:'快速动作',dynamic:'快速动作',
   amplitude:'大幅动作',boneseed:'BONES-SEED',lafan:'LAFAN',amass:'AMASS'};
const subsetNames={all:'全组',both_own10:'双方腕踝 P95 ≤ 10 mm',both_strict10:'双方四端分别 ≤ 10 mm',
  both_simultaneous10:'双方同帧最大值 P95 ≤ 10 mm',error_diff_2mm:'腕踝 P95 差均 ≤ 2 mm',
  triple_own10:'T、B40、Q40 共同 ≤ 10 mm',T_screened:'仅按 T 常规过筛',T_released:'仅按 T 最终过筛',trigger:'触发重试'};
const signals = {peak:'幅度峰',float:'浮脚',slip:'附加滑移',slide_direction:'滑动方向',short_window:'短窗',
  long_window:'长窗',persistent_elbow:'持续肘向偏差',check_knee:'膝向待查',handExtra:'手部多转',
  returnRad:'额外往返',twistSigned:'上臂净扭转',floor_unknown:'地面依据不足',branch:'分支',jitter:'抖动',
  ground:'穿地',self:'自碰',velocity:'速度',tendon:'耦合',limit:'关节限位',world:'世界系',subphase:'子相位',
  excess:'局部多转',local:'局部换支疑点',detour:'绕远',long_arc:'长窗多转',elbow:'肘向偏差',knee:'膝向偏差',
  touch:'接近',order:'前后关系',lost:'关系丢失',left_arm:'左臂',right_arm:'右臂',left_leg:'左腿',right_leg:'右腿',waist:'腰部'};
const candidates={base:'保留首解',firm:'顺序初值',arms:'替换手臂初值',axis:'肩轴保护',cue:'定向修正',more:'同时间上限续算'};
const metrics={
  released:'最终过筛',screened:'常规筛查',passed:'基础检查',branchClear:'无分支相关疑点',own10:'腕踝 P95 均 ≤ 10 mm',
  released10:'过筛且双项 ≤ 10 mm',wrist95:'腕 P95 · mm',ankle95:'踝 P95 · mm',wrist99:'腕 P99 · mm',
  ankle99:'踝 P99 · mm',relativeW95:'去骨盆位移后腕 P95 · mm',relativeA95:'去骨盆位移后踝 P95 · mm',
  base95:'骨盆位置 P95 · mm',pelvisDeg95:'骨盆朝向 P95 · °',chestDeg95:'躯干朝向 P95 · °',
  upper95:'上臂方向 P95 · °',forearm95:'前臂方向 P95 · °',leg95:'腿段方向 P95 · °',
  elbowOffset95:'肘横向偏差 P95 · mm',wristDeg95:'腕朝向 P95 · °',ankleDeg95:'踝朝向 P95 · °',
  handRate:'手部角速度向量误差 · rad/s',handIncrement:'100 ms 手转角差 · °',fastMAE:'连贯快转误差 · rad/s',
  twistSigned:'净扭转偏差峰值 · rad',returnExcess:'额外往返峰值 · rad',
  float95:'浮脚高度 P95 · mm',planted95:'静支撑位移偏差 P95 · mm',slide95:'滑动向量偏差 P95 · mm',
  peakErrMean:'峰幅相对偏差 · %',phase95:'时序绝对差 P95 · ms',jerk:'关节加加速度 RMS · rad/s³',
  quiet:'低速段抖动 · rad/s',near1:'距关节限位 1° 内时间 · %',seconds:'生成用时 · 工作秒',measuredSeconds:'生成与复核 · 工作秒'};
const translate = name => signals[name] || (name.startsWith('dense_')?'密查 · '+translate(name.slice(6)):name);
const human = name => M[name] || name;
const text = (tag, content, cls='')=>{const n=document.createElement(tag);n.className=cls;n.textContent=content;return n};
const number=(v,n=2)=>v==null?'—':v.toFixed(n);
const signed=(v,n=2)=>v==null?'—':(v>0?'+':'')+number(v,n);
const alertList = a=>Object.keys(a||{}).map(translate).join('、')||'过筛';
const option=(v,k)=>new Option(k,v);
const row=(node,values,head=false)=>{const tr=document.createElement('tr');for(const val of values){
 const el=document.createElement(head?'th':'td'); if(val instanceof Node) el.append(val);else el.textContent=val;
 tr.append(el);}node.append(tr);return tr};
const btn=(label,fn,cls='')=>{const n=text('button',label,cls);n.addEventListener('click',fn);return n};
const callClip=(id,frame,a,b)=>{window.openTrace(id,frame,a,b);$('viewer').scrollIntoView()};
const link=(url,label)=>{const n=text('a',label);n.href=url;return n};
const codeSummary=(m)=>R.totals[m];
$('verdict').append('按实验前锁定的规则，默认使用 ',text('strong','R3 + '+R.choice),'。'+R.verdict);
for(const key of Object.keys(R.pairs)){
 const [a,b]=key.split('|'); $('pair').add(option(key,human(a)+' → '+human(b)))}
$('pair').value='T|'+final;
function comparisons(){
 const old=$('subset').value;
 const sections=R.pairs[$('pair').value];
 $('subset').replaceChildren();
 for(const k in sections){
  const name=subsetNames[k]||group[k.split('_').pop()]||k;
  $('subset').add(option(k,name+' · '+sections[k].ids.length))}
 if(sections[old])$('subset').value=old;
 effects()
}
const primaryFields=new Set(['released','released10','wrist95','ankle95','upper95','forearm95','float95','slide95','handRate','jerk']);
const expanded=$('expanded');
expanded.onclick=()=>{
 const yes=expanded.getAttribute('aria-expanded')!=='true';
 expanded.setAttribute('aria-expanded',String(yes));expanded.textContent=yes?'收起详细指标 ↑':'展开全部指标 ↓';
 for(const tr of $('effects').querySelectorAll('tr.detail'))tr.hidden=!yes;
};
function effects(){
 const p=$('pair').value, [a,b]=p.split('|'),s=$('subset').value,data=R.pairs[p][s];
 const clips=data.ids;
 $('titleL').textContent=human(a)+'　→　'+human(b);$('titleR').textContent='最终筛查 · '+clips.length+' 段';
 $('population').textContent=clips.length===0?'两种方法没有共同满足条件的录制。':
  '每格对应一条录制，点按可打开逐帧对照。'+(s==='all'?'腕、踝分别按各自缩放后的目标评分。':'此处仅用于分层描述，默认选型始终使用全部录制。');
 $('baseName').textContent=human(a); $('candName').textContent=human(b);
 const cells=$('blocks'),counts=$('counts'), values=[0,0,0,0];
 const names=['两者过筛','新增过筛','新增待审','两者待审'];
 cells.replaceChildren();counts.replaceChildren();
 for(const id of clips){
   const g=R.rows[id],i=(g[a].released?0:1)+(g[b].released?0:2);
   values[i]++;
   const item=btn('',()=>callClip(id,null,a,b),'s'+i);
   item.dataset.clip=id;item.classList.toggle('current',id===$('choose').value);item.title=id+' · '+g.T.action+' · '+names[i];item.setAttribute('aria-label',item.title);
   cells.append(item)
 }
 for(let i=0;i<4;i++){const span=text('span','');span.append(text('mark','','s'+i),names[i]+' '+values[i]);counts.append(span)}
 const rows=$('effects').tBodies[0];rows.replaceChildren();
 for(const [k,name] of Object.entries(metrics)){
   const m=data.stats[k]; if(!m)continue;
   const detail=!primaryFields.has(k);
   function fold(t){if(detail){t.classList.add('detail');t.hidden=expanded.getAttribute('aria-expanded')!=='true'}}
   if(!m.n){fold(row(rows,[name,'0','—','—','—','—','—']));continue}
   const bool=m.estimand==='rate', digits=k==='jerk'?1:bool?1:2, f=bool||['peakErrMean','near1'].includes(k)?100:1;
   const sign=v=>signed(v*f,digits),delta=sign(m.estimate)+(bool?' 个百分点':'');
   const x=bool?m.count_before:number(m.before*f,digits),y=bool?m.count_after:number(m.after*f,digits);
   let tr=row(rows,[name,m.n,x,y,delta,sign(m.low)+' 至 '+sign(m.high),m.direction==='descriptive'?'—':m.better+' / '+m.worse]);
   fold(tr);
   if(Math.abs(m.estimate)>1e-8 && m.direction!=='descriptive')tr.cells[4].className=((m.direction==='lower')===(m.estimate<0))?'good':'bad'
 }
 $('explainStats').textContent='每列报过筛数或逐段中位数。变化按同一录制先做差，负的误差变化表示改善。缺少该类证据的录制不计入分母。'
}
$('pair').onchange=comparisons;$('subset').onchange=effects;comparisons();

function list(){
 const body=$('record').tBodies[0],term=$('search').value.trim().toLowerCase(),f=$('filter').value;
 body.replaceChildren();
 for(const id of ids){
   const g=R.rows[id],a=g.T,b=g[final],c=g.B40_full,d=g.Q40_full;
   const keep={all:true,pending:!b.released,regress:a.released&&!b.released,rescued:!a.released&&b.released,
     changed:c.changed||d.changed,tried:c.retry||d.retry};
   if(!keep[f]||!(id+' '+a.action+' '+a.dataset+' '+(group[a.group]||'')).toLowerCase().includes(term))continue;
   const name=btn(id,()=>callClip(id,null,'T',final),'link');
   const action=text('span',a.action);action.append(text('small',(group[a.group]||a.group)+' · '+number(a.duration,1)+' 秒'));
   const result=p=>text('span',(p.released?'✓ ':'△ ')+number(p.wrist95)+' / '+number(p.ankle95)+(p.changed?' *':''),p.released?'good':'bad');
   const tr=row(body,[name,action,result(a),result(c),result(d),b.released?'—':alertList(b.alerts)]);
   tr.dataset.clip=id;tr.classList.toggle('selected',$('choose').value===id)
 }
 $('matchCount').textContent=body.rows.length?'共 '+body.rows.length+' 段。各列为腕 / 踝 P95（毫米），✓ 过筛，△ 待审，* 表示重试后更换轨迹。':'没有符合条件的录制，可更换筛选条件或清空搜索。'
}
$('filter').onchange=list;$('search').oninput=list;list();
let scene=0;
function film(reset){
 const d=R.movies[scene],v=$('film'),s=$('speed').value;
 const frame=reset?0:v.currentTime*($('film').dataset.prev==='normal'?120:30);
 const path='media/'+d.name+'/'+$('angle').value+'/';
 v.poster=path+'preview.png';v.dataset.prev=s;v.onloadedmetadata=()=>{if(frame)v.currentTime=Math.min(v.duration,frame/(s==='normal'?120:30))};
 v.src=path+s+'.mp4';v.load();
 $('filmName').textContent=d.title;$('filmMeta').textContent=d.id+'　'+d.start+'–'+d.stop+' 帧';
 $('filmNote').textContent=d.note;
 for(const [i,t] of [...$('scenes').children].entries())t.setAttribute('aria-current',String(i===scene));
}
for(const [n,d] of R.movies.entries()){const b=btn('',()=>{scene=n;film(true)});b.append(text('small',String(n+1).padStart(2,'0')),d.title);$('scenes').append(b)}
$('angle').onchange=$('speed').onchange=()=>film(false);
$('jump').onclick=()=>{const d=R.movies[scene];$('film').pause();const n=Math.round($('film').currentTime*($('speed').value==='normal'?120:30));$('metric').value=d.metric;
 callClip(d.id, Math.min(d.stop,d.start+n), d.left, d.right)};
if(R.movies.length)film(true);
else{$('video').hidden=true;document.querySelector('nav a[href="#video"]').hidden=true}
const description={T:'团队文档近似重建',H:'同一分层算法换用 R3 目标',B40:'近目标降权，固定初解',Q40:'常权二次项，固定初解',
 B40_full:'近目标降权，含重试回退',Q40_full:'常权二次项，含重试回退'};
for(const k of new Set([final,'B40_full','Q40_full','T','H','B40','Q40'])){
 const m=codeSummary(k),dir='packs/'+k+'/';
 row($('archives').tBodies[0],[human(k)+(k===final?' · 默认':''),description[k],link(dir+'screened.zip',m.released+' 段 ZIP'),
 link(dir+'pending.zip',(m.total-m.released)+' 段 ZIP'),link(dir+'index.csv','索引 CSV')]);
}
for(const [path,title] of R.links)$('references').append(link(path,title))
