'use strict';
(()=>{
 const $p=$('poses'),$c=$('chart'), $bar=$('scrub');
 const ink='#17333c', sea='#00746b', rust='#b74d24',line='#cddbd7',ground='#e4ece8';
 let data, selected, current=0, camera=0, up=false, frame=0, playing=false, req, loadId=0, pending, clipScale;
 const fields=['wrist95','ankle95','upper95','forearm95','elbowStrictValid','handRate','jerk','twistSigned','returnRad','float95','slide95'];
 const names={elbowStrictValid:'肘向可判 · %',returnRad:'超预算往返 · rad'};
 function unpack(s){
   const raw=atob(s),out=new Uint8Array(raw.length);
   for(let i=0;i<raw.length;i++)out[i]=raw.charCodeAt(i);
   return new Int16Array(out.buffer)
 }
 function resize(canvas){
   const r=Math.min(2,window.devicePixelRatio||1),w=canvas.clientWidth,h=canvas.clientHeight;
   if(canvas.width!==Math.round(r*w)||canvas.height!==Math.round(r*h)){
     canvas.width=Math.round(r*w);canvas.height=Math.round(r*h)
   }
   const c=canvas.getContext('2d');c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);return {c,w,h}
 }
 function edge(ctx,p,q,col,l=1,dash=[]){
   ctx.lineWidth=l;ctx.strokeStyle=col;ctx.setLineDash(dash);
   ctx.beginPath();ctx.moveTo(...p.slice(0,2));ctx.lineTo(...q.slice(0,2));ctx.stroke()
 }
 function dot(ctx,p,s,col,outline=null){
   ctx.setLineDash([]);ctx.beginPath();ctx.arc(p[0],p[1],s,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();
   if(outline){ctx.lineWidth=1.25;ctx.strokeStyle=outline;ctx.stroke()}
 }
 const segments=[[0,1,0],[0,2,0],[0,3,0],[2,3,0],[2,4,1],[3,5,2],[4,6,1],[5,7,2],[6,14,1],[7,16,2],[14,15,1],
 [16,17,2],[1,8,0],[1,9,0],[8,9,0],[8,10,1],[9,11,2],[10,12,1],[11,13,2],[12,18,1],[13,19,2]];
 const world=(p,i,j)=>p[63*i+j];
 function bounds(){
   let span=800,z0=-50,z1=1430;
   for(const {p} of selected){
     for(let i=0;i<data.count;i++){
       const mx=world(p,i,0),my=world(p,i,1);
       for(let j=0;j<63;j+=3){
         const z=world(p,i,j+2);
         z0=Math.min(z0,z);z1=Math.max(z1,z);
         span=Math.max(span,Math.hypot(world(p,i,j)-mx,world(p,i,j+1)-my));
       }
     }
   }
   clipScale={span,z0,z1:z1+60};
 }
 function drawPoses(){
   if(!data)return;
   const {c,w,h}=resize($p);
   const {span,z0,z1}=clipScale;
   const az=camera*Math.PI/180,ca=Math.cos(az),sa=Math.sin(az),ce=up?.1:.993,se=up?.995:.118;
   const factor=Math.min(.88*w/6/span,.88*h/(ce*(z1-z0)+2*se*span));
   const bone=Math.max(2.2,Math.min(11,factor*37)), width=w/3;
   for(let k=0;k<3;k++){
     const {p,goal}=selected[k], ox=world(p,frame,0),oy=world(p,frame,1), center=(.5+k)*width;
     c.save();c.beginPath();c.rect(k*width,0,width,h);c.clip();
     c.fillStyle=k===1?'#f3f6f2':'#fcfcf7';c.fillRect(k*width,0,width,h);
     const project=(x,y,z)=>{
       const depth=ca*(x-ox)+sa*(y-oy), side=sa*(x-ox)-ca*(y-oy);
       return [center+factor*side,h/2-factor*(ce*(z-(z0+z1)/2)-se*depth),ce*depth+se*z]
     }
     const at=(j,i=frame)=>project(world(p,i,3*j),world(p,i,3*j+1),world(p,i,3*j+2));
     const cx=200*Math.round(ox/200),cy=200*Math.round(oy/200);
     for(let n=-8;n<=8;n++){
       const x=cx+n*200,y=cy+n*200;
       edge(c,project(x,cy-1600,0),project(x,cy+1600,0),ground);
       edge(c,project(cx-1600,y,0),project(cx+1600,y,0),ground)
     }
     if($('trail').checked){
       for(let j=12;j<=13;j++)for(let i=Math.max(frame-58,0);i<frame;i++){
         c.globalAlpha=Math.max(.12,.65-(frame-i)*.01);edge(c,at(j,i),at(j,i+1),j===12?sea:rust,1.8)
       }
       c.globalAlpha=1
     }
     const pts=Array.from({length:21},(_,j)=>at(j));
     const hues=[ink,sea,rust];
     const order=segments.map(([a,b,hue])=>({a,b,hue,z:(pts[a][2]+pts[b][2])/2})).sort((x,y)=>x.z-y.z);
     c.lineCap='round';c.lineJoin='round';
     for(const {a,b,hue} of order){
       const thick=b===1?1.6:b>13?.79:b>7?1:1.2;
       const r=bone*thick;
       const color=hues[hue];
       edge(c,pts[a],pts[b],color,r);
       dot(c,pts[b],r*.64,color);
       if(b<14)dot(c,pts[b],Math.max(.72,r*.27),'#f4f7f4');
     }
     dot(c,pts[0],bone*1.12,ink);dot(c,pts[0],bone*.4,'#fcfcf7');
     // Source and G1 neck offsets differ. Show the measured chest axis rather than an artificial head.
     const mid=[(pts[8][0]+pts[9][0])/2,(pts[8][1]+pts[9][1])/2];
     edge(c,mid,pts[20],ink,1.3,[3,2]);dot(c,pts[20],2.25,ink);
     if(goal&&$('anchor').checked){
       [12,13,6,7].forEach((tip,j)=>{
          const start=frame*12+j*3, v=project(goal[start],goal[start+1],goal[start+2]);
          const color=j%2?rust:sea;
          edge(c,pts[tip],v,color,1,[2,2]);dot(c,v,Math.max(3.8,bone*1.1),'rgba(255,255,255,.14)',color)
       })
     }
     c.restore();
     if(k>0)edge(c,[k*width,0],[k*width,h],line)
   }
 }
 function val(track,i){
   const key=+$('metric').value,raw=track.values[i*8+key]/10;
   if(key===4||key===5)return raw<-900?null:raw<0?-raw-.1:raw;
   return raw<0?null:raw;
 }
 function loose(t,i){
   const k=+$('metric').value;return (k===4||k===5)&&t.values[i*8+k]<0
 }
 let chartFloor=0,canvasCache,cacheStamp;
 function plot(){
   const {c,w,h}=resize($c);
   const a=selected[1],b=selected[2], x=i=>44+i*(w-57)/(data.count-1),idx=+$('metric').value;
   if(!canvasCache||cacheStamp!==w+'|'+h+'|'+idx){
     let top=idx<4?10:idx<6?180:25;
     for(const s of [a,b])for(let i=0;i<data.count;i++)top=Math.max(top,val(s,i)||0);
     const step=top<25?5:top<110?10:top<250?20:50;
     top=Math.ceil(top/step)*step;
     const y=v=>h-20-(h-36)*v/top;
     chartFloor=h-20;
     c.font='12px "Noto Sans CJK SC",sans-serif';c.fillStyle='#52676c';c.textAlign='right';
     for(let i=0;i<3;i++){
       const v=i*top/2;
       edge(c,[44,y(v)],[w-12,y(v)],line);c.fillText(String(v),36,y(v)+4)
     }
     if(idx<=5){
       const ref=idx<4?10:90;edge(c,[44,y(ref)],[w-12,y(ref)],'#8f927c',1,[5,5])
     }
     c.textAlign='left';c.fillText('0 s',44,h-3);c.textAlign='right';c.fillText(((data.count-1)/120).toFixed(2)+' s',w-10,h-3);
     for(const [series,col] of [[a,rust],[b,sea]]){
       for(let i=1;i<data.count;i++){
         let v=val(series,i),u=val(series,i-1);
         if(v===null||u===null)continue;
         const weak=loose(series,i)||loose(series,i-1);
         if(weak&&Math.floor(x(i)/4)%2===0)continue;
         edge(c,[x(i-1),y(u)],[x(i),y(v)],col,1.65)
       }
     }
     const pic=document.createElement('canvas');pic.width=$c.width;pic.height=$c.height;pic.getContext('2d').drawImage($c,0,0);
     canvasCache={pic,y};cacheStamp=w+'|'+h+'|'+idx;
   }else c.drawImage(canvasCache.pic,0,0,w,h);
   edge(c,[x(frame),7],[x(frame),chartFloor+4],ink,1.35);
   for(const [s,color,tag] of [[a,rust,'liveL'],[b,sea,'liveR']]){
     const v=val(s,frame);
     if(v!==null)dot(c,[x(frame),canvasCache.y(v)],3.8,color,'#fbfcf9');
     $(tag).textContent=s.name+'  '+(v===null?'不可判':number(v,1)+(loose(s,frame)?' · 宽松':''))
   }
 }
 function draw(v){
   if(!data)return;
   frame=Math.max(0,Math.min(data.count-1,Math.round(v)));
   $bar.value=frame;$('clock').textContent=frame+' / '+(data.count-1)+'　'+number(frame/120,3)+' s';
   $('clock').title='原录制帧 '+data.clock[frame];drawPoses();plot()
 }
 function pause(){
   if(req)cancelAnimationFrame(req);playing=false;$('play').textContent='播放'
 }
 function toggle(){
   if(!data||playing){pause();return}
   if(frame>=data.count-1)draw(0);
   playing=true;$('play').textContent='暂停';
   let last=performance.now(),i=frame;
   function tick(now){
     i+=(now-last)*.12*(+$('rate').value);last=now;draw(Math.floor(i));
     if(frame<data.count-1&&playing)req=requestAnimationFrame(tick);else pause()
   }
   req=requestAnimationFrame(tick)
 }
 const change=(n)=>{pause();draw(n)};
 $bar.oninput=()=>change(+$bar.value);
 $('minus').onclick=()=>change(frame-1); $('plus').onclick=()=>change(frame+1); $('play').onclick=toggle;
 $('cam').onchange=()=>{up=$('cam').value==='top';camera=up?0:+$('cam').value;drawPoses()};
 $('anchor').onchange=$('trail').onchange=drawPoses;
 $('metric').onchange=()=>{if(data)plot()};
 function drag(canvas,fn){
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);const x=e.clientX,v=camera;
   fn(e,x,v);canvas.onpointermove=f=>{if(canvas.hasPointerCapture(f.pointerId))fn(f,x,v)}}
 }
 drag($c,e=>{if(data)change((data.count-1)*(e.clientX-$c.getBoundingClientRect().left-44)/($c.clientWidth-57))});
 drag($p,(e,x,v)=>{up=false;camera=v+(e.clientX-x)*.75;$('cam').value='free';drawPoses()});
 function highlight(){
   for(const x of document.querySelectorAll('[data-clip]'))x.classList.toggle(x.tagName==='TR'?'selected':'current',x.dataset.clip===ids[current])
 }
 function brief(a,b){
   const t=$('single');t.tHead.replaceChildren();t.tBodies[0].replaceChildren();
   const apps=[a,b],titles=['量测','腕 P95','踝 P95','上臂 °','前臂 °','肘可判 %','手转速误差','加加速度','净扭转','往返','浮脚','滑移'];
   const tr=row(t.tHead,titles,true);
   fields.forEach((v,i)=>{tr.cells[i+1].title=names[v]||metrics[v]});
   for(const s of apps){
     row(t.tBodies[0],[s.name,...fields.map(k=>{
       const val=s.row[k]; if(val==null)return '—';return number(k==='elbowStrictValid'?100*val:val,k==='jerk'?0:2)
     })])
   }
   $('signals').replaceChildren();
   for(const s of apps){
     const f=text('div','');
     f.append(text('h3',s.name+'　'+alertList(s.row.alerts),s.row.released?'good':'bad'));
     for(const e of s.alerts){
       const detail=translate(e.kind)+' · '+translate(e.part)+'　'+e.start+'–'+e.stop+' 帧';
       const b=btn(detail,()=>{if(e.kind==='elbow')$('metric').value=e.part==='left_arm'?'4':'5';change(e.peak)},'link');
       b.title='跳到第 '+e.peak+' 帧';f.append(b)
     }
     $('signals').append(f)
   }
 }
 const veto={no_improvement:'综合代价未降',lost_screen:'常规筛查回退',no_angular_reduction:'转角减幅不足',
   new_hand_excursion:'手部异常迁移',weak_axis_local:'局部肩轴补偿未改善',weak_axis_full:'整段肩轴补偿未改善'};
 function decisions(){
   const root=$('decisions');root.replaceChildren();
   for(const key of ['B40','Q40']){
     const d=data.decisions[key];const winners=d.selected;
     root.append(text('p',key+'　'+(Object.keys(d.triggered).length?'触发 '+alertList(d.triggered)+'。最终'+candidates[winners.full]+'。':'首解过筛，未重试。')));
     if(Object.keys(d.scores).length===1)continue;
     const div=text('div','','scroll'),table=document.createElement('table');
     const head=table.createTHead(),body=table.createTBody();div.append(table);root.append(div);
     row(head,['加载候选','代价 ↓','剩余疑点','是否替换','未选原因或条件'],true);
     for(const [k,s] of Object.entries(d.scores)){
       const n=k==='base'?key:key+'_try_'+k;
       const b=btn(candidates[k],()=>callClip(data.id,frame,key,n),'link');
       row(body,[b,number(s.loss,3),alertList(s.alerts),winners.full===k?'选中':k==='more'?'仅作对照':'未选',
          s.reasons.map(r=>veto[r]||r).join(' / ')||'—'])
     }
   }
 }
 function refresh(){
   if(!data)return;
   pause();canvasCache=null;
   const robot=(key,id)=>{
     const n=data.alias[key]||key,t=data.methods[n],name=human(key);
     $(id).textContent=t.row.released?'过筛':'待审';$(id).className=t.row.released?'':'bad';
     return {...t,p:unpack(t.body),values:unpack(t.chart),goal:unpack(data.mapping[t.row.scale]),name}
   };
   selected=[{p:unpack(data.human)},robot($('left').value,'statusLeft'),robot($('right').value,'statusRight')];
   bounds();brief(selected[1],selected[2]);draw(frame)
 }
 $('left').onchange=$('right').onchange=refresh;
 window.ROTO_TRACE=x=>{
   if(!pending||x.id!==ids[current])return;
   data=x;frame=pending.frame??Math.floor(.38*data.count);
   const keys=[...Object.keys(x.alias),...Object.keys(x.methods).filter(s=>!(s in x.alias))];
   for(const el of ['left','right']){
     const sel=$(el),v=pending[el];sel.replaceChildren();
     for(const k of keys)sel.add(option(k,human(k)));
     sel.value=keys.includes(v)?v:(el==='left'?'T':final);
   }
   $('action').textContent=(group[x.source]||x.source)+'　/　'+(group[x.group]||x.group)+'　/　'+R.rows[x.id].T.action+'　·　'+x.count+' 帧　·　原帧 '+x.clock[0]+'–'+x.clock.at(-1);
   $('waiting').hidden=true;$bar.max=x.count-1;
   pending=null;refresh();decisions();
 };
 window.openTrace=(id,start,left,right)=>{
   pause();
   if(!ids.includes(id))return;
   const same=data&&data.id===id;
   current=ids.indexOf(id);$('choose').value=id;highlight();
   pending={frame:start,left:left||$('left').value||'T',right:right||$('right').value||final};
   if(same){window.ROTO_TRACE(data);return}
   const stamp=++loadId;
   $('waiting').hidden=false;$('waiting').textContent='正在读取本地轨迹…';
   data=null;
   const script=document.createElement('script');
   script.src='traces/'+encodeURIComponent(id)+'.js';
   script.onerror=()=>{if(stamp===loadId)$('waiting').textContent='找不到这条轨迹，请保持 traces 文件夹与页面在一起。'};
   script.onload=()=>script.remove();
   document.body.append(script)
 };
 for(const id of ids)$('choose').add(option(id,id+' · '+R.rows[id].T.action));
 $('choose').onchange=()=>window.openTrace($('choose').value);
 $('next').onclick=()=>window.openTrace(ids[(current+1)%ids.length]);
 $('prev').onclick=()=>window.openTrace(ids[(current+ids.length-1)%ids.length]);
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 $('film').addEventListener('play',pause);
 document.addEventListener('keydown',e=>{
   if(/^(INPUT|SELECT|TEXTAREA|BUTTON|VIDEO|A|SUMMARY)$/.test(e.target.tagName)||e.ctrlKey||e.altKey||e.metaKey)return;
   const pos=$p.getBoundingClientRect();if(pos.top>innerHeight||pos.bottom<0)return;
   if(e.code==='Space'){e.preventDefault();toggle()}
   if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();change(frame+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?12:1))}
 });
 new ResizeObserver(()=>{if(data){canvasCache=null;draw(frame)}}).observe($('stage'));
 window.openTrace(ids.includes('r3-transitions-18-02')?'r3-transitions-18-02':ids[0],155,'T',final);
})();
