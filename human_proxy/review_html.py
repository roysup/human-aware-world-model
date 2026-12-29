"""Self-contained HTML review pages and SUMMARY.md for the manual BC_train / H_proxy choice.

Built from bc_models/carroll_recipe_<layout>/review/*.json (human_proxy.review_candidates). Nothing
here ranks candidates for selection: tables are in seed order (sortable by the reader), and the
pages contain no recommendation.
"""
from __future__ import annotations

import datetime
import html
import json
import os

from .features import make_mdp
from .review_candidates import load_review, LAYOUTS
from .train_bc_carroll import SEEDS

PAPER = {"cramped_room": "Cramped Room", "asymmetric_advantages": "Asymmetric Advantages",
         "coordination_ring": "Coordination Ring", "forced_coordination": "Forced Coordination",
         "counter_circuit_o_1order": "Counter Circuit"}


def _layout_data(layout):
    sp, xp = load_review(layout)
    mdp = make_mdp(layout)
    cands = []
    for ds in ("bc_train", "h_proxy"):
        for s in SEEDS:
            r = sp.get(f"{ds}_seed{s}")
            if r is None:
                continue
            cands.append({"tag": r["tag"], "dataset": ds, "seed": s, "summary": r["summary"], "fit": r["fit"],
                          "representative": r["representative"], "trajectories": r["trajectories"],
                          "sha": r["model_sha256"][:12]})
    pe = []
    for x in xp:
        pe.append({"bc_train": x["bc_train"], "h_proxy": x["h_proxy"], "n_games": x["n_games_per_condition"],
                   "eval_seed": x["eval_seed"], "same_seed": x["same_seed_pair"],
                   "conditions": {k: {"seat0": v["seat0"], "seat1": v["seat1"], "summary": v["summary"],
                                      "representative": v["representative"], "trajectories": v["trajectories"]}
                                  for k, v in x["conditions"].items()}})
    evaluated = {(x["bc_train"], x["h_proxy"]) for x in pe}
    by = {c["tag"]: c["summary"] for c in cands}
    pairs = []
    for b in SEEDS:
        for h in SEEDS:
            sb, sh = by.get(f"bc_train_seed{b}"), by.get(f"h_proxy_seed{h}")
            if sb is None or sh is None:
                continue
            pairs.append({"bc": b, "h": h, "bc_mean": sb["mean"], "h_mean": sh["mean"], "diff": sh["mean"] - sb["mean"],
                          "same_seed": b == h, "evaluated": (f"bc_train_seed{b}", f"h_proxy_seed{h}") in evaluated})
    return {"layout": layout, "paper": PAPER.get(layout, layout), "terrain": ["".join(r) for r in mdp.terrain_mtx],
            "candidates": cands, "pairs": pairs, "paireval": pe}


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:16px;color:#222;background:#fff;font-size:14px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:16px;margin:22px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
.note{color:#555;font-size:13px;max-width:1100px} a{color:#1f5fa8}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0} th,td{border:1px solid #ddd;padding:3px 6px;text-align:right}
th{background:#f3f3f3;cursor:pointer;position:sticky;top:0} td.l,th.l{text-align:left}
tr.bc td.l:first-child{border-left:4px solid #1f77b4} tr.hp td.l:first-child{border-left:4px solid #d62728}
.grp{font-weight:600}.panes{display:flex;flex-wrap:wrap;gap:18px}.pane{border:1px solid #ddd;border-radius:6px;padding:8px;min-width:360px}
.ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0} select,button{font-size:13px}
.info{font-family:Consolas,Menlo,monospace;font-size:12px;white-space:pre;line-height:1.35;margin-top:4px}
.small{font-size:12px;color:#555} .legend span{display:inline-block;margin-right:12px}
.sw{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:4px;vertical-align:middle}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const AN = ['N','S','E','W','STAY','INT'];
const DIRV = [[0,-1],[0,1],[1,0],[-1,0]];
const PCOL = ['#1f77b4','#ff7f0e'];
function fmt(x,d=1){return (x===null||x===undefined||isNaN(x))?'–':Number(x).toFixed(d)}
function pct(x){return (x===null||isNaN(x))?'–':(100*x).toFixed(0)+'%'}
// ------------------------------------------------------------------ tables
function seatCells(s,i){const z=s.seat[i];return [fmt(z.deliveries_per_game,2),fmt(z.onions_potted_per_game,1),fmt(z.soups_plated_per_game,2),
  fmt(z.counter_drops_per_game,1),pct(z.action_dist.STAY),pct(z.move_frac),pct(z.unstuck_rate),fmt(z.policy_entropy,2)]}
function candTable(){
  const H=['Candidate','Group','Team score','SE','Median','IQR','Zero-score games','Soups/game','P0 share of deliveries','Both seats deliver',
   'P0 deliv.','P0 potted','P0 plated','P0 drops','P0 STAY','P0 move','P0 unstuck','P0 entropy',
   'P1 deliv.','P1 potted','P1 plated','P1 drops','P1 STAY','P1 move','P1 unstuck','P1 entropy',
   'NLL other group','NLL train','Val NLL (leaky)','Val min epoch'];
  let h='<table id="ct"><thead><tr>'+H.map((x,i)=>'<th'+(i<2?' class="l"':'')+' data-i="'+i+'">'+x+'</th>').join('')+'</tr></thead><tbody>';
  for(const c of D.candidates){const s=c.summary,f=c.fit;
    const row=[c.tag,c.dataset==='bc_train'?'BC_train':'H_proxy',fmt(s.mean),fmt(s.se),fmt(s.median,0),fmt(s.q25,0)+'–'+fmt(s.q75,0),pct(s.frac_zero),fmt(s.soups_per_game,2),
      pct(s.p0_delivery_share),pct(s.games_both_seats_deliver),...seatCells(s,0),...seatCells(s,1),
      fmt(f.other_group_games.nll,3),fmt(f.train.nll,3),fmt(f.val_timestep_leaky.nll,3),f.val_curve_min_epoch];
    h+='<tr class="'+(c.dataset==='bc_train'?'bc':'hp')+'">'+row.map((x,i)=>'<td'+(i<2?' class="l"':'')+'>'+x+'</td>').join('')+'</tr>'}
  h+='</tbody></table>';document.getElementById('cands').innerHTML=h;
  document.querySelectorAll('#ct th').forEach(th=>th.onclick=()=>sortTable('ct',+th.dataset.i));
}
function sortTable(id,col){const t=document.getElementById(id),b=t.tBodies[0],rows=[...b.rows];
  const dir=t.dataset.sc==col&&t.dataset.sd=='a'?'d':'a';t.dataset.sc=col;t.dataset.sd=dir;
  const v=r=>{const x=r.cells[col].textContent;const n=parseFloat(x);return isNaN(n)?x:n};
  rows.sort((a,b)=>{const p=v(a),q=v(b);return (p>q?1:p<q?-1:0)*(dir=='a'?1:-1)});rows.forEach(r=>b.appendChild(r))}
function pairMatrix(){const el=document.getElementById('pairs');const P=D.pairs;if(!P.length){el.innerHTML='';return}
  const S=[...new Set(P.map(p=>p.bc))],H=[...new Set(P.map(p=>p.h))];const g=(b,h)=>P.find(p=>p.bc===b&&p.h===h);
  const bm=b=>g(b,H[0]).bc_mean,hm=h=>g(S[0],h).h_mean;
  let t='<table id="pm"><thead><tr><th class="l">BC_train \\ H_proxy</th>'+H.map(h=>'<th>H '+h+'<br><span class="small">'+fmt(hm(h))+'</span></th>').join('')+'</tr></thead><tbody>';
  for(const b of S){t+='<tr><th class="l">BC '+b+' <span class="small">('+fmt(bm(b))+')</span></th>';
    for(const h of H){const p=g(b,h);t+='<td'+(p.same_seed?' style="background:#f4f4f4"':'')+'>'+(p.diff>=0?'+':'')+fmt(p.diff)+(p.same_seed?' †':'')+(p.evaluated?' <b>[evaluated]</b>':'')+'</td>'}t+='</tr>'}
  const pos=P.filter(p=>p.diff>0).length;
  el.innerHTML=t+'</tbody></table><p class="small">Cell = H_proxy self-play − BC_train self-play (100 games each), the quantity behind Carroll\'s heuristic that H_proxy should score slightly higher. '+
   '<b>All 25 pairings are eligible.</b> '+pos+' of 25 have H_proxy higher. † Same seed: with our RNG scheme (seed_only_v1) the two models start from identical initial weights; they are trained on disjoint human games. '+
   'Carroll\'s same-index models started from different weights. This is documented as a methodological deviation and is shown for information only; it is not a selection criterion.</p>'}
function pairEvalTable(){const el=document.getElementById('paireval');if(!D.paireval.length){el.innerHTML='<p class="small">No chosen pair evaluated yet. Carroll\'s evaluation of a chosen pair (40 games per condition) is run with <code>python -m human_proxy.review_candidates paireval --layout '+D.layout+' --pair BC_SEED H_SEED</code>.</p>';return}
  const N={bc_train_selfplay:'BC_train self-play',h_proxy_selfplay:'H_proxy self-play',bc_train_P0:'BC_train in P0, H_proxy in P1',h_proxy_P0:'H_proxy in P0, BC_train in P1'};
  let h='<table id="pt"><thead><tr><th class="l">Pair</th><th class="l">Condition</th><th>Games</th><th>Team score</th><th>SE</th><th>Median</th><th>Zero-score games</th><th>P0 share of deliveries</th><th>P0 deliv.</th><th>P1 deliv.</th><th>P0 potted</th><th>P1 potted</th><th>P0 STAY</th><th>P1 STAY</th><th>P0 unstuck</th><th>P1 unstuck</th></tr></thead><tbody>';
  for(const x of D.paireval){for(const [k,o] of Object.entries(x.conditions)){const s=o.summary;
    h+='<tr><td class="l">'+x.bc_train+' + '+x.h_proxy+(x.same_seed?' †':'')+'</td><td class="l">'+(N[k]||k)+'</td><td>'+s.n_games+'</td><td>'+fmt(s.mean)+'</td><td>'+fmt(s.se)+'</td><td>'+fmt(s.median,0)+'</td><td>'+pct(s.frac_zero)+'</td><td>'+pct(s.p0_delivery_share)+'</td><td>'+fmt(s.seat[0].deliveries_per_game,2)+'</td><td>'+fmt(s.seat[1].deliveries_per_game,2)+'</td><td>'+fmt(s.seat[0].onions_potted_per_game,1)+'</td><td>'+fmt(s.seat[1].onions_potted_per_game,1)+'</td><td>'+pct(s.seat[0].action_dist.STAY)+'</td><td>'+pct(s.seat[1].action_dist.STAY)+'</td><td>'+pct(s.seat[0].unstuck_rate)+'</td><td>'+pct(s.seat[1].unstuck_rate)+'</td></tr>'}}
  el.innerHTML=h+'</tbody></table>'}
// ------------------------------------------------------------------ score chart (SVG)
function chart(){const C=D.candidates;if(!C.length)return;const W=Math.max(520,C.length*58+80),H=230,pad=40;
  const all=C.flatMap(c=>[c.summary.q75,c.summary.mean+c.summary.se]);const ymax=Math.max(...all)*1.12||1;
  const y=v=>H-pad-(v/ymax)*(H-2*pad);let s='<svg width="'+W+'" height="'+H+'" style="background:#fff">';
  for(let k=0;k<=4;k++){const v=ymax*k/4;s+='<line x1="'+pad+'" x2="'+(W-10)+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#eee"/><text x="'+(pad-6)+'" y="'+(y(v)+4)+'" font-size="10" text-anchor="end">'+v.toFixed(0)+'</text>'}
  C.forEach((c,i)=>{const x=pad+30+i*58,col=c.dataset==='bc_train'?'#1f77b4':'#d62728',m=c.summary;
    s+='<line x1="'+x+'" x2="'+x+'" y1="'+y(m.q25)+'" y2="'+y(m.q75)+'" stroke="'+col+'" stroke-width="8" stroke-opacity="0.18"/>';
    s+='<line x1="'+(x-7)+'" x2="'+(x+7)+'" y1="'+y(m.median)+'" y2="'+y(m.median)+'" stroke="'+col+'" stroke-opacity="0.5"/>';
    s+='<line x1="'+x+'" x2="'+x+'" y1="'+y(m.mean-m.se)+'" y2="'+y(m.mean+m.se)+'" stroke="'+col+'" stroke-width="2"/>';
    s+='<circle cx="'+x+'" cy="'+y(m.mean)+'" r="4" fill="'+col+'"/>';
    s+='<text x="'+x+'" y="'+(H-pad+14)+'" font-size="10" text-anchor="middle">'+(c.dataset==='bc_train'?'BC ':'H ')+c.seed+'</text>';
    s+='<text x="'+x+'" y="'+(y(m.mean+m.se)-5)+'" font-size="10" text-anchor="middle">'+m.mean.toFixed(1)+'</text>'});
  s+='<text x="'+pad+'" y="14" font-size="11">Self-play team score (100 games): dot = mean ± SE; shaded bar = interquartile range; tick = median</text></svg>';
  document.getElementById('chart').innerHTML=s}
// ------------------------------------------------------------------ replay viewer
function sources(){const out=[];for(const c of D.candidates){for(const [lab,gi] of Object.entries(c.representative)){
  const fr=c.trajectories[String(gi)];if(fr)out.push({key:c.tag+'|'+lab,label:c.tag+' self-play — '+lab+' game (#'+gi+', '+c.summary.returns[gi]+')',frames:fr,seats:[c.tag,c.tag]})}}
  for(const x of D.paireval){for(const [k,o] of Object.entries(x.conditions)){for(const [lab,gi] of Object.entries(o.representative)){const fr=o.trajectories[String(gi)];
    if(fr)out.push({key:'pe|'+k+'|'+lab,label:'pair eval: '+o.seat0+' (P0) + '+o.seat1+' (P1) — '+lab+' of '+o.summary.n_games+' (#'+gi+', '+o.summary.returns[gi]+')',frames:fr,seats:[o.seat0,o.seat1]})}}}
  return out}
const SRC=sources();
function drawIcon(g,kind,cx,cy,r){if(kind==='o'){g.fillStyle='#f2c230';g.beginPath();g.arc(cx,cy,r,0,7);g.fill();g.strokeStyle='#a07a00';g.stroke()}
  else if(kind==='d'){g.fillStyle='#fff';g.beginPath();g.arc(cx,cy,r,0,7);g.fill();g.strokeStyle='#777';g.lineWidth=2;g.stroke();g.lineWidth=1}
  else if(kind==='s'){g.fillStyle='#fff';g.beginPath();g.arc(cx,cy,r,0,7);g.fill();g.strokeStyle='#777';g.stroke();g.fillStyle='#e8742a';g.beginPath();g.arc(cx,cy,r*0.65,0,7);g.fill()}}
function Pane(id){const el=document.getElementById(id);this.el=el;
  el.innerHTML='<div class="ctl"><select class="src"></select></div><div class="ctl"><button class="b0">⏮</button><button class="bm">◀</button><button class="bp">▶ play</button><button class="bn">▶|</button>'+
   '<select class="sp"><option value="2">slow</option><option value="6" selected>normal</option><option value="15">fast</option><option value="40">very fast</option></select>'+
   '<input class="sl" type="range" min="0" max="400" value="0" style="width:200px"></div><canvas class="cv"></canvas><canvas class="tl" height="46"></canvas><div class="info"></div>';
  this.sel=el.querySelector('.src');SRC.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.label;this.sel.appendChild(o)});
  this.cv=el.querySelector('.cv');this.tl=el.querySelector('.tl');this.info=el.querySelector('.info');this.sl=el.querySelector('.sl');this.t=0;this.timer=null;
  const T=D.terrain,tile=Math.max(44,Math.min(78,Math.floor(440/T[0].length)));this.tile=tile;this.cv.width=T[0].length*tile;this.cv.height=T.length*tile;this.tl.width=this.cv.width;
  this.sel.onchange=()=>{this.load(+this.sel.value)};el.querySelector('.b0').onclick=()=>this.go(0);el.querySelector('.bm').onclick=()=>this.go(this.t-1);
  el.querySelector('.bn').onclick=()=>this.go(this.t+1);this.bp=el.querySelector('.bp');this.bp.onclick=()=>this.toggle();this.sp=el.querySelector('.sp');this.sp.onchange=()=>{if(this.timer){this.toggle();this.toggle()}};
  this.sl.oninput=()=>this.go(+this.sl.value);this.tl.onclick=e=>{const r=this.tl.getBoundingClientRect();this.go(Math.round((e.clientX-r.left)/r.width*(this.F.length-1)))};}
Pane.prototype.load=function(i){this.S=SRC[i];this.F=this.S.frames;this.cum=[0];this.by=[[0,0]];for(let k=0;k<this.F.length-1;k++){const r=this.F[k].r||[0,0];
  this.cum.push(this.cum[k]+r[0]+r[1]);this.by.push([this.by[k][0]+r[0],this.by[k][1]+r[1]])}this.sl.max=this.F.length-1;this.go(0)};
Pane.prototype.toggle=function(){if(this.timer){clearInterval(this.timer);this.timer=null;this.bp.textContent='▶ play'}else{this.bp.textContent='⏸ pause';
  this.timer=setInterval(()=>{if(this.t>=this.F.length-1){this.toggle();return}this.go(this.t+1)},1000/(+this.sp.value))}};
Pane.prototype.go=function(t){this.t=Math.max(0,Math.min(this.F.length-1,t));this.sl.value=this.t;this.draw();this.drawTL();this.text()};
Pane.prototype.draw=function(){const g=this.cv.getContext('2d'),T=D.terrain,s=this.tile,f=this.F[this.t];g.clearRect(0,0,this.cv.width,this.cv.height);
  const col={'X':'#d8c4a0','P':'#6b6b6b','O':'#f6e7b0','D':'#e6e6e6','S':'#b7e4b0',' ':'#fbfbf7','T':'#f4b6b6'};
  for(let y=0;y<T.length;y++)for(let x=0;x<T[0].length;x++){const c=T[y][x];g.fillStyle=col[c]||'#fff';g.fillRect(x*s,y*s,s,s);g.strokeStyle='#ccc';g.strokeRect(x*s,y*s,s,s);
    g.fillStyle='#555';g.font=(s*0.22)+'px sans-serif';g.textAlign='left';
    if(c==='O'){drawIcon(g,'o',x*s+s*0.5,y*s+s*0.5,s*0.16);g.fillText('onions',x*s+3,y*s+s*0.95)}
    if(c==='D'){drawIcon(g,'d',x*s+s*0.5,y*s+s*0.5,s*0.17);g.fillText('dishes',x*s+3,y*s+s*0.95)}
    if(c==='S'){g.fillText('serve',x*s+3,y*s+s*0.95)}
    if(c==='P'){g.fillStyle='#3d3d3d';g.beginPath();g.arc(x*s+s/2,y*s+s/2,s*0.38,0,7);g.fill()}}
  for(const o of f.o){const [x,y,k]=o;const cx=x*s+s/2,cy=y*s+s/2;
    if(k==='s'&&T[y][x]==='P'){const n=o[3],st=o[4];for(let j=0;j<n;j++)drawIcon(g,'o',cx+(j-1)*s*0.22,cy-s*0.06,s*0.1);
      g.font='bold '+(s*0.22)+'px sans-serif';g.textAlign='center';g.fillStyle=st===-2?'#7CFC00':'#fff';g.fillText(st===-2?'ready':(st>=0?'cook '+st:n+'/3'),cx,cy+s*0.27)}
    else drawIcon(g,k,cx,cy,s*0.17)}
  f.p.forEach((p,i)=>{const [x,y,d,h]=p,cx=x*s+s/2,cy=y*s+s/2,r=s*0.3;
    if(f.u&&f.u[i]){g.strokeStyle='#e00';g.lineWidth=3;g.beginPath();g.arc(cx,cy,r+5,0,7);g.stroke();g.lineWidth=1}
    g.fillStyle=PCOL[i];g.beginPath();g.arc(cx,cy,r,0,7);g.fill();const [dx,dy]=DIRV[d];
    g.beginPath();g.moveTo(cx+dx*r*1.35,cy+dy*r*1.35);g.lineTo(cx+dx*r*0.6-dy*r*0.5,cy+dy*r*0.6+dx*r*0.5);g.lineTo(cx+dx*r*0.6+dy*r*0.5,cy+dy*r*0.6-dx*r*0.5);g.fill();
    g.fillStyle='#fff';g.font='bold '+(s*0.26)+'px sans-serif';g.textAlign='center';g.fillText('P'+i,cx,cy+s*0.09);
    if(h)drawIcon(g,h,cx+dx*r*0.9+(dy?r*0.9:0),cy+dy*r*0.9-(dx?r*0.9:0),s*0.13)});
  if(this.t>0){const r=this.F[this.t-1].r||[0,0];for(let i=0;i<2;i++)if(r[i]>0){g.fillStyle=PCOL[i];g.font='bold '+(s*0.4)+'px sans-serif';g.textAlign='left';g.fillText('+'+r[i]+' P'+i,4,s*0.42+i*s*0.4)}}};
Pane.prototype.drawTL=function(){const g=this.tl.getContext('2d'),W=this.tl.width,H=this.tl.height,n=this.F.length-1,mx=Math.max(20,this.cum[n]);
  g.clearRect(0,0,W,H);g.fillStyle='#fafafa';g.fillRect(0,0,W,H);g.strokeStyle='#999';g.beginPath();
  for(let k=0;k<=n;k++){const x=k/n*W,y=H-4-this.cum[k]/mx*(H-12);k?g.lineTo(x,y):g.moveTo(x,y)}g.stroke();
  for(let k=0;k<n;k++){const r=this.F[k].r||[0,0];for(let i=0;i<2;i++)if(r[i]>0){g.fillStyle=PCOL[i];g.fillRect(k/n*W-1,H-10,3,8)}}
  g.strokeStyle='#e00';g.beginPath();g.moveTo(this.t/n*W,0);g.lineTo(this.t/n*W,H);g.stroke();g.fillStyle='#333';g.font='10px sans-serif';g.textAlign='left';g.fillText('score '+this.cum[n]+' (click to jump)',4,10)};
Pane.prototype.text=function(){const f=this.F[this.t],n=this.F.length-1;const hn={'':'nothing','o':'onion','d':'dish','s':'soup'};
  let s='t = '+this.t+' / '+n+'   team score '+this.cum[this.t]+'   deliveries P0 '+this.by[this.t][0]/20+' · P1 '+this.by[this.t][1]/20+'\n';
  f.p.forEach((p,i)=>{s+='P'+i+' ('+this.S.seats[i]+'): holds '+hn[p[3]]+(f.a?'   next action '+AN[f.a[i]]+(f.u[i]?'  [unstuck rule fired]':''):'')+'\n'});this.info.textContent=s};
candTable();pairMatrix();pairEvalTable();chart();
const A=new Pane('paneA'),B=new Pane('paneB');A.load(0);B.load(Math.min(SRC.length-1,3));B.sel.value=Math.min(SRC.length-1,3);
document.getElementById('sync').onclick=()=>{A.go(0);B.go(0);if(!A.timer)A.toggle();if(!B.timer)B.toggle()};
"""


def _layout_page(data, created):
    L = data["layout"]
    j = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    other = " · ".join(f'<a href="{l}.html">{PAPER[l]}</a>' for l in LAYOUTS if l != L)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(data['paper'])}: human-model candidates</title>
<style>{CSS}</style></head><body>
<h1>{html.escape(data['paper'])} (<code>{L}</code>): BC_train and H_proxy candidates</h1>
<div class="note"><a href="index.html">All layouts</a> · {other}<br>
Carroll's released recipe (random 85/15 sample split per seed, fixed epochs, final epoch, corrected 64-d features), 5 seeds per group.
<b>Self-play</b> = the candidate paired with itself (one independent agent per seat), 100 games × 400 steps, eval seed 64; the replays below are exact
re-plays of those games (verified game by game). Per-seat columns: P0/P1 are the two seats of the same model, so they show how the
work is divided, which matters most on the asymmetric layouts. Events come from overcooked_ai's own log. <b>No PPO_BC, WM or HAWM result is used anywhere
on this page, and nothing here is a recommendation.</b> Built {created}.</div>
<h2>Self-play of every candidate</h2><div class="legend small"><span><i class="sw" style="background:#1f77b4"></i>BC_train</span><span><i class="sw" style="background:#d62728"></i>H_proxy</span>
Click a column header to sort. deliv./potted/plated/drops = per game; STAY/move = share of the seat's actions; unstuck = share of steps where the 2019 rule fired;
entropy = the model's own action entropy (nats, before the unstuck rule); NLL other group = fit to the other group's human games (held out; diagnostic only).</div>
<div id="chart"></div><div id="cands" style="overflow-x:auto"></div>
<h2>All 25 BC_train × H_proxy pairings</h2><div id="pairs"></div>
<h2>Evaluation of a chosen pair (Carroll's protocol: 40 games per condition)</h2><div id="paireval"></div>
<h2>Replays (side by side)</h2>
<div class="note">For each candidate: its median-scoring, best and worst self-play game; for an evaluated pair: the median game of each condition.
P0 is blue, P1 orange; the triangle shows the facing direction; a red ring marks a step where the unstuck rule fired. Pots show onions and cooking state.
<button id="sync">play both from t = 0</button></div>
<div class="panes"><div class="pane" id="paneA"></div><div class="pane" id="paneB"></div></div>
<script type="application/json" id="data">{j}</script>
<script>{JS}</script></body></html>"""


def _index_page(all_data, created):
    rows = []
    for d in all_data:
        cells = []
        for c in d["candidates"]:
            s = c["summary"]
            cells.append(f"<td>{'BC' if c['dataset']=='bc_train' else 'H'} {c['seed']}</td><td>{s['mean']:.1f} ± {s['se']:.1f}</td>"
                         f"<td>{100*s['p0_delivery_share']:.0f}%</td><td>{100*s['frac_zero']:.0f}%</td>")
        rows.append(f'<h2><a href="{d["layout"]}.html">{html.escape(d["paper"])}</a></h2><table><tr><th class="l">Candidate</th>'
                    f'<th>Self-play (100 games)</th><th>P0 share of deliveries</th><th>Zero-score games</th></tr>' +
                    "".join(f"<tr>{c}</tr>" for c in cells) + "</table>" +
                    (f'<p class="small">{len(d["paireval"])} chosen pair(s) evaluated (40 games per condition) on the layout page.</p>' if d["paireval"] else ""))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Human-model candidates: review</title><style>{CSS}</style></head><body>
<h1>Human-model candidates for the manual BC_train / H_proxy choice</h1>
<div class="note">Carroll-recipe candidates of all five layouts (5 BC_train + 5 H_proxy each). Each layout page has the full self-play table
(team and per-seat behaviour, fit diagnostics), a score chart, the 5 × 5 matrix of all BC_train × H_proxy pairings (all 25 eligible),
the 40-game evaluation of a chosen pair (Carroll's protocol) and a side-by-side replay viewer.
The rule-v1 proposals of 20 Oct 2026 are not used: the user selects manually, as Carroll did. No PPO_BC, WM or HAWM performance is used. Built {created}.</div>
{''.join(rows)}</body></html>"""


def _md(all_data, created):
    out = [f"# Human-model candidates: self-play review (built {created})", "",
           "Carroll's released recipe, 5 seeds per group. Self-play: 100 games × 400 steps, the model in both seats, eval seed 64.",
           "Per seat: deliveries, onions potted, soups plated and counter drops (hand-offs) per game; STAY share of actions; unstuck rate. "
           "\"NLL other\" is the fit to the other group's held-out human games (diagnostic only). "
           "No PPO_BC, WM or HAWM result is used. Nothing here is a recommendation.", ""]
    for d in all_data:
        out += [f"## {d['paper']} (`{d['layout']}`)", "",
                "| Candidate | Team score | Median | Zero games | P0 share of deliveries | P0 deliv. / potted / plated / drops | P1 deliv. / potted / plated / drops | STAY P0 / P1 | Unstuck P0 / P1 | NLL other |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for c in d["candidates"]:
            s, f = c["summary"], c["fit"]
            a, b = s["seat"]
            out.append(f"| {c['tag']} | {s['mean']:.1f} ± {s['se']:.1f} | {s['median']:.0f} | {100*s['frac_zero']:.0f}% | "
                       f"{100*s['p0_delivery_share']:.0f}% | {a['deliveries_per_game']:.2f} / {a['onions_potted_per_game']:.1f} / {a['soups_plated_per_game']:.2f} / {a['counter_drops_per_game']:.1f} | "
                       f"{b['deliveries_per_game']:.2f} / {b['onions_potted_per_game']:.1f} / {b['soups_plated_per_game']:.2f} / {b['counter_drops_per_game']:.1f} | "
                       f"{100*a['action_dist']['STAY']:.0f}% / {100*b['action_dist']['STAY']:.0f}% | "
                       f"{100*a['unstuck_rate']:.0f}% / {100*b['unstuck_rate']:.0f}% | {f['other_group_games']['nll']:.3f} |")
        if d["pairs"]:
            hs = sorted({p["h"] for p in d["pairs"]}, key=SEEDS.index)
            bs = sorted({p["bc"] for p in d["pairs"]}, key=SEEDS.index)
            cell = {(p["bc"], p["h"]): p for p in d["pairs"]}
            out += ["", "All 25 pairings (all eligible): H_proxy self-play − BC_train self-play. † same seed (shared initial "
                        "weights; documented deviation, not a selection criterion).", "",
                    "| BC_train \\ H_proxy | " + " | ".join(f"H {h} ({cell[(bs[0], h)]['h_mean']:.1f})" for h in hs) + " |",
                    "|---|" + "---|" * len(hs)]
            for b in bs:
                out.append(f"| BC {b} ({cell[(b, hs[0])]['bc_mean']:.1f}) | " + " | ".join(
                    f"{cell[(b, h)]['diff']:+.1f}{' †' if cell[(b, h)]['same_seed'] else ''}" for h in hs) + " |")
        if d["paireval"]:
            out += ["", "Evaluation of a chosen pair (40 games per condition):", "",
                    "| Pair | P0 | P1 | Team score | P0 share of deliveries | P0 deliv. | P1 deliv. |", "|---|---|---|---|---|---|---|"]
            for x in d["paireval"]:
                for o in x["conditions"].values():
                    s = o["summary"]
                    out.append(f"| {x['bc_train']} + {x['h_proxy']} | {o['seat0']} | {o['seat1']} | {s['mean']:.1f} ± {s['se']:.1f} | "
                               f"{100*s['p0_delivery_share']:.0f}% | {s['seat'][0]['deliveries_per_game']:.2f} | {s['seat'][1]['deliveries_per_game']:.2f} |")
        out.append("")
    return "\n".join(out)


def build(layouts, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    created = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    all_data = []
    for L in layouts:
        d = _layout_data(L)
        all_data.append(d)
        with open(os.path.join(out_dir, f"{L}.html"), "w", encoding="utf-8") as f:
            f.write(_layout_page(d, created))
        print(f"[review] wrote {os.path.join(out_dir, L + '.html')} ({len(d['candidates'])} candidates, "
              f"{len(d['pairs'])} pairings, {len(d['paireval'])} evaluated pairs)")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(_index_page(all_data, created))
    with open(os.path.join(out_dir, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(_md(all_data, created))
    print(f"[review] wrote index.html and SUMMARY.md in {out_dir}")
