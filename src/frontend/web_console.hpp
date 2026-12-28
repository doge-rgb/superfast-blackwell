#pragma once
#include <string>
#include <string_view>

namespace sf::api {
inline std::string console_html(int port) {
    return R"PAGE(<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><title>Superfast • Blackwell</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<link rel="stylesheet" href="/web/style.css">
<script defer src="/web/app.js"></script>
</head><body data-port=")PAGE"+std::to_string(port)+R"PAGE(">
<header><div class="brand"><b>↯</b> Superfast <span>Blackwell</span></div>
<label>API key <input id="key" type="password" placeholder="Optional" autocomplete="off" size="13"></label>
<button id="connect">Connect</button><a href="/docs">API docs ↗</a></header>
<main>
<section class="heading"><h1 id="model">Inference console</h1><strong id="status">Connecting</strong></section>
<p id="notice" role="alert"></p>
<section class="meters">
<article><label>Decode · tok/s</label><output id="decode">–</output><svg viewBox="0 0 140 25"><polyline id="spark"/></svg></article>
<article><label>Prefill · tok/s</label><output id="prefill">–</output></article>
<article><label>KV pool · tokens</label><output id="kv">–</output><progress value="0" id="fill"></progress></article>
<article><label>Active slots</label><output id="running">–</output><div id="slots"></div></article>
<article><label>Memory · GiB</label><output id="rss">–</output><small id="memory"></small></article>
</section>
<nav><button data-tab="play">Playground</button><button data-tab="monitor">Requests</button>
<button data-tab="ops">Controls &amp; pricing</button><button data-tab="logs">Logs</button>
<button data-tab="guides">Guides</button></nav>
<section id="play" class="workspace">
<article><div id="dialog" aria-live="polite"><p>Start a conversation with your local model.</p></div>
<textarea id="prompt" rows="4" placeholder="Ask a question …" aria-label="Message"></textarea>
<div class="row"><button id="send" class="main">Send ↗</button><button id="answer" disabled>Answer Now</button>
<button id="cancel" disabled>Stop</button><button id="reset">New chat</button></div></article>
<article class="settings"><h2>Generation</h2>
<label>Thinking<select id="effort"><option>high</option><option>none</option><option>low</option><option>medium</option><option>xhigh</option></select></label>
<label>Temperature<input id="temperature" type="number" min="0" max="2" step=".1" value=".6"></label>
<label>Output limit<input id="tokens" type="number" min="1" max="1048576" value="1024"></label>
<label>Images, video or documents<input id="files" type="file" multiple></label>
<label>Tool definitions<textarea id="tools" rows="5" placeholder='[{"type":"function","function":{…}}]'></textarea></label>
<small>Tool calls are displayed for review. Nothing is executed.</small></article>
</section>
<section id="monitor" class="workspace">
<article><div class="row"><button id="refresh">Refresh</button><button data-post="/api/monitor/clear">Clear</button></div><div id="requests"></div></article>
<article><h2>Request details</h2><pre id="details">Choose a request to inspect its input, output and timing.</pre></article></section>
<section id="ops" class="workspace">
<article><h2>Model lifecycle</h2><div class="row">
<button data-post="/pause">Pause</button><button data-post="/wake">Wake</button>
<button data-post="/sleep">Sleep</button><button data-post="/v1/load">Load</button>
<button data-post="/v1/unload">Unload</button><button data-post="/v1/cache/clear">Clear cache</button></div>
<h2>Usage totals</h2><pre id="cost"></pre><button data-post="/api/totals-reset">Reset totals</button></article>
<article class="settings"><h2>USD per million tokens</h2>
<label>Input<input type="number" step="any" min="0" id="input"></label>
<label>Output<input type="number" step="any" min="0" id="output"></label>
<label>Cache write<input type="number" step="any" min="0" id="cache_write" placeholder="Use input price"></label>
<label>Cache hit<input type="number" step="any" min="0" id="cache_hit" placeholder="Use input price"></label>
<button id="price" class="main">Apply pricing</button></article></section>
<section id="logs"><article><h2>Recent server events</h2><pre id="events"></pre></article></section>
<section id="guides" class="workspace">
<article><form class="row" id="search"><input id="query" type="search" maxlength="512" aria-label="Search guides" value="playground" required>
<button class="main">Search</button></form><div id="matches"></div></article>
<article><pre id="guide"></pre></article></section>
<footer>Direct-Blackwell · OpenRM / UVM · QMD 5.0</footer>
</main></body></html>)PAGE";
}

inline constexpr std::string_view console_css = R"STYLE(
:root{font:15px/1.5 system-ui,sans-serif;background:#101414;color:#eef2ef;--line:#34403e;--dim:#a8b4b0;--accent:#bded85;--panel:#19201f}
*{box-sizing:border-box}body,p,h1,h2{margin:0}
body{background:radial-gradient(ellipse 75% 25% at 90% 0,#1e3126,transparent);min-height:100vh}
header,.row,.heading,nav,.brand{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{border-bottom:1px solid var(--line);padding:15px max(calc((100vw - 1280px)/2),3%);background:#101414bb}
main{width:min(94%,1280px);margin:auto}.heading{margin:34px 0 16px;justify-content:space-between}
.brand{font-size:19px;font-weight:650;letter-spacing:-.5px;flex:1}
.brand b{display:grid;place-items:center;width:34px;height:34px;border-radius:10px;color:#101414;font-size:24px;background:var(--accent)}
.brand span,small,footer,label{color:var(--dim)}small{display:block}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:clamp(22px,3vw,32px);letter-spacing:-1px}h2{font-size:17px;margin:0 0 14px}
strong{border-radius:20px;padding:4px 12px;color:var(--accent);background:#24352b}
input,select,textarea,button{background:#111716;color:inherit;border:1px solid var(--line);padding:9px 12px;border-radius:9px;font:inherit}
textarea{width:100%;resize:vertical}input:focus,textarea:focus{outline:1px solid var(--accent)}
button{cursor:pointer;transition:background .15s}button:hover{background:#36443e}button:disabled{opacity:.45;cursor:default}
button.main{background:var(--accent);color:#102014;font-weight:650}
.meters{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px}
article{border:1px solid var(--line);border-radius:15px;padding:20px;background:var(--panel);min-width:0}
output{display:block;font-size:25px;letter-spacing:-1px;font-weight:600;font-variant-numeric:tabular-nums;margin:7px 0}
.meters label{font-size:13px}svg{width:100%;height:24px}polyline{stroke:var(--accent);fill:none;stroke-width:2}
progress{accent-color:var(--accent);max-width:100%}
#slots{display:grid;grid-template-columns:repeat(16,1fr);gap:3px}#slots i{height:5px;background:var(--line);border-radius:3px}#slots .live{background:var(--accent)}
nav{margin:24px 0 18px;gap:4px}nav button{border-color:transparent;background:transparent;color:var(--dim)}
nav .selected{color:var(--accent);border-color:var(--line);background:#1c2c23}
.workspace{display:grid;grid-template-columns:2fr 1fr;gap:16px;align-items:start}
.settings label{display:grid;gap:5px;margin-bottom:14px}.settings input{width:100%}
pre,#dialog{overflow:auto;max-height:55vh;overflow-wrap:anywhere;white-space:pre-wrap;line-height:1.55}
pre{font-size:13px}#dialog{min-height:31vh;padding:8px 4px}#dialog p,#dialog details{margin-bottom:16px}
#dialog .user{text-align:right;color:var(--accent)}details{color:var(--dim)}summary{cursor:pointer}
#requests,#matches{max-height:60vh;overflow:auto}#requests button,#matches button{display:block;margin-top:8px;width:100%;text-align:left}
#monitor,#guides{grid-template-columns:minmax(270px,2fr) 3fr}
#guide{white-space:pre-wrap;font:inherit;margin-top:0;line-height:1.6}
#query{flex:1;min-width:0}
.row{margin:10px 0 18px}#notice{color:#ffb898;margin-bottom:14px}footer{padding:28px 0;font-size:12px}
[hidden]{display:none!important}
@media(max-width:760px){header{font-size:13px}.brand{flex-basis:100%}.workspace,#monitor,#guides{grid-template-columns:1fr}
.meters{grid-template-columns:repeat(2,1fr)}article{padding:14px}.meters article:last-child{grid-column:span 2}
nav button{padding:8px;font-size:13px}#dialog{min-height:25vh}output{font-size:21px}}
)STYLE";
inline constexpr std::string_view console_js = R"SCRIPT(
'use strict';
const $=id=>document.getElementById(id), all=s=>document.querySelectorAll(s)
const apiPort=document.body.dataset.port, base=new URL(location.origin)
if(+apiPort)base.port=apiPort
const postTo=p=>p.startsWith('/v1/chat')||p==='/v1/answer_now'?new URL(p,base):p
async function http(path,data,signal){
  const headers={}
  if($('key').value)headers.Authorization='Bearer '+$('key').value
  if(data)headers['Content-Type']='application/json'
  const r=await fetch(postTo(path),{method:data?'POST':'GET',headers,signal,body:JSON.stringify(data)})
  if(!r.ok){
    if(r.status===401)throw new Error('Enter your API key and press Connect.')
    const s=await r.text()
    let reason
    try{reason=JSON.parse(s).error?.message}catch{}
    throw new Error(reason||s.slice(0,400)||r.statusText)
  }
  return r
}
const json=async(...args)=>(await http(...args)).json()
function notice(e){$('notice').textContent=e.name==='AbortError'?'Stopped':e.message||String(e)}
async function sse(response,onEvent){
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
  let part=''
  try{
    for(;;){
      const {value,done}=await reader.read()
      if(done)break
      const lines=(part+value).split('\n')
      part=lines.pop()
      for(let line of lines){
        if(!line.startsWith('data:'))continue
        const payload=line.slice(5).trim()
        if(payload==='[DONE]')return
        if(payload)onEvent(JSON.parse(payload))
      }
    }
  }finally{await reader.cancel()}
}
let initialized=false, history=[]
const num=n=>Number(n).toLocaleString(undefined,{maximumFractionDigits:1})
const prices=['input','output','cache_write','cache_hit']
function render(s){
  $('model').textContent=s.model
  $('status').textContent=s.status
  $('decode').textContent=num(s.throughput.live_decode_tok_s)
  $('prefill').textContent=num(s.throughput.last_prefill_tok_s)
  history.push(s.throughput.live_decode_tok_s)
  history=history.slice(-48)
  $('spark').setAttribute('points',history.map((n,i)=>i*3+','+(24-n*22/Math.max(1,...history))).join(' '))
  $('kv').textContent=num(s.kv_cache.used_tokens)
  $('fill').value=s.kv_cache.used_tokens/Math.max(1,s.kv_cache.capacity_tokens)
  $('running').textContent=s.active_decode_slots+' / '+s.max_running
  $('rss').textContent=num(s.memory.process_rss_gib)
  $('memory').textContent='KV '+num(s.memory.kv_pool_gib)+' · Work '+num(s.memory.gpu_workspace_gib)
  $('slots').replaceChildren(...s.slots.map(slot=>{
    const dot=document.createElement('i')
    dot.title=slot.request_id||'Idle'
    dot.className=slot.is_processing?'live':''
    return dot
  }))
  const t=s.totals
  $('cost').textContent='Requests  '+num(t.requests)+'\nInput     '+num(t.prompt)+'\nReused    '+num(t.reused)+'\nOutput    '+num(t.written)+'\nUSD       '+Number(t.cost_usd).toFixed(6)
  if(!initialized)for(let p of prices)$(p).value=t['cost_'+p+'_per_million']
  initialized=true
}
async function refresh(){
  const data=await json('/api/monitor')
  $('requests').replaceChildren(...data.requests.reverse().map(r=>{
    const b=document.createElement('button')
    b.textContent=[r.id,r.path,r.state,r.usage.completion_tokens+' tok'].join(' · ')
    b.onclick=async()=>{try{$('details').textContent=JSON.stringify(await json('/api/monitor?id='+encodeURIComponent(r.id)),null,2)}catch(e){notice(e)}}
    return b
  }))
}
$('refresh').onclick=()=>refresh().catch(notice)
async function browse(){
  const q=$('query').value.trim()
  if(!q)return
  const hits=(await json('/api/docs/search?q='+encodeURIComponent(q))).results
  $('matches').replaceChildren()
  $('guide').textContent=hits.length?'Opening guide…':'No matching results.'
  for(const hit of hits){
    const b=document.createElement('button'),snippet=document.createElement('small')
    b.textContent=hit.heading
    snippet.textContent=hit.snippet
    b.append(snippet)
    b.onclick=async()=>{
      try{
        const page=await json('/api/docs/read?path='+encodeURIComponent(hit.path))
        $('guide').textContent=page.content
      }catch(e){notice(e)}
    }
    $('matches').append(b)
  }
  $('matches').firstElementChild?.click()
}
$('search').onsubmit=e=>{e.preventDefault();browse().catch(notice)}
function select(tab){
  all('[data-tab]').forEach(b=>{
    b.classList.toggle('selected',tab===b.dataset.tab)
    $(b.dataset.tab).hidden=tab!==b.dataset.tab
  })
  if(tab==='monitor')$('refresh').click()
  if(tab==='guides')browse().catch(notice)
}
all('[data-tab]').forEach(b=>b.onclick=()=>select(b.dataset.tab))
select(location.pathname==='/api-monitor'?'monitor':'play')
all('[data-post]').forEach(b=>b.onclick=async()=>{
  if(b.dataset.post==='/api/totals-reset'&&!confirm('Reset saved usage totals?'))return
  try{
    b.disabled=true
    const result=await json(b.dataset.post,{})
    $('notice').textContent=result.status||'Done'
    if(b.dataset.post.includes('monitor'))await refresh()
  }catch(e){notice(e)}finally{b.disabled=false}
})
$('price').onclick=async()=>{
  const body={}
  for(let p of prices)body['cost_'+p+'_per_million']=$(p).value===''?null:+$(p).value
  try{await json('/api/pricing',body);$('notice').textContent='Pricing applied'}catch(e){notice(e)}
}
const uid=()=>crypto.getRandomValues(new Uint32Array(4)).join('-')
let active,session=uid(),messages=[]
function filePart(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader()
    reader.onerror=()=>reject(reader.error)
    reader.onload=()=>{
      if(file.type.startsWith('image/'))resolve({type:'image_url',image_url:{url:reader.result}})
      else if(file.type.startsWith('video/'))resolve({type:'video_url',video_url:{url:reader.result}})
      else resolve({type:'file',file:{filename:file.name,file_data:reader.result}})
    }
    reader.readAsDataURL(file)
  })
}
function paragraph(text='',cls=''){
  const node=document.createElement('p')
  node.className=cls
  node.textContent=text
  $('dialog').append(node)
  return node
}
$('reset').onclick=()=>{
  messages=[]
  session=uid()
  $('dialog').replaceChildren()
}
$('cancel').onclick=()=>active?.abort()
$('send').onclick=async()=>{
  $('notice').textContent=''
  const text=$('prompt').value.trim(), files=Array.from($('files').files)
  if(!text&&!files.length)return
  active=new AbortController()
  $('send').disabled=$('reset').disabled=true
  $('cancel').disabled=false
  try{
    const content=files.length?[{type:'text',text},...await Promise.all(files.map(filePart))]:text
    const req={model:$('model').textContent,messages:[...messages,{role:'user',content}],session_id:session,reasoning_effort:$('effort').value,
      stream:true,max_tokens:+$('tokens').value,temperature:+$('temperature').value}
    if($('tools').value.trim()){
      req.tools=JSON.parse($('tools').value)
      if(!Array.isArray(req.tools))throw Error('Tool definitions must be a JSON array.')
    }
    if(!messages.length)$('dialog').replaceChildren()
    paragraph([text,...files.map(f=>f.name)].join(' '),'user')
    const details=document.createElement('details'), summary=document.createElement('summary'), body=document.createElement('div')
    summary.textContent='Reasoning'
    details.append(summary,body)
    details.hidden=true
    $('dialog').append(details)
    const out=paragraph(),tools=paragraph()
    $('answer').disabled=req.reasoning_effort==='none'
    $('answer').onclick=()=>json('/v1/answer_now',{session_id:session}).catch(notice)
    const response=await http('/v1/chat/completions',req,active.signal)
    $('prompt').value=$('files').value=''
    await sse(response,event=>{
      if(event.error)throw Error(event.error.message)
      const d=event.choices?.[0]?.delta
      if(!d)return
      if(d.reasoning_content){details.hidden=false;body.append(d.reasoning_content)}
      if(d.content){out.append(d.content);$('answer').disabled=true}
      if(d.tool_calls)tools.append(JSON.stringify(d.tool_calls,null,2))
      $('dialog').scrollTop=$('dialog').scrollHeight
    })
    if(out.textContent)messages=[...req.messages,{role:'assistant',content:out.textContent}]
  }catch(e){notice(e)}
  finally{
    $('send').disabled=$('reset').disabled=false
    $('answer').disabled=$('cancel').disabled=true
  }
}
let connection
$('connect').onclick=()=>{
  connection?.abort()
  const signal=(connection=new AbortController()).signal
  $('notice').textContent=''
  $('events').textContent=''
  const feed=async(path,fn)=>{
    while(!signal.aborted){
      try{await sse(await http(path,undefined,signal),fn)}
      catch(e){if(!signal.aborted)notice(e)}
      if(!signal.aborted)await new Promise(done=>setTimeout(done,3000))
    }
  }
  feed('/api/state/stream',s=>{
    if($('notice').textContent==='Model loading')$('notice').textContent=''
    render(s)
  })
  feed('/api/logs/stream',x=>{
    $('events').textContent=($('events').textContent+x.entries.map(e=>new Date(e.time*1000).toLocaleTimeString()+'  '+e.text+'\n').join('')).slice(-48000)
    $('events').scrollTop=$('events').scrollHeight
  })
}
$('prompt').onkeydown=e=>{
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();$('send').click()}
}
$('key').onkeydown=e=>{if(e.key==='Enter')$('connect').click()}
$('connect').click()
)SCRIPT";
} // namespace sf::api
