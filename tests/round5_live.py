"""Local Direct server integration. No external client, network or credentials."""
import base64
import http.client
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT/'bin/superfast'
WORK = ROOT/'build/direct/live-tests'
WORK.mkdir(exist_ok=True, parents=True)
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    PORT = sock.getsockname()[1]


def call(path, body=None, expected=200):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=150)
    try:
        c.request('POST' if body is not None else 'GET', path, None if body is None else json.dumps(body),
                  {'Content-Type':'application/json'})
        res = c.getresponse()
        data = res.read()
        assert res.status == expected, (path,res.status,data[:800])
        return json.loads(data)
    finally:
        c.close()


def photo(rgb):
    ppm = b'P6\n128 128\n255\n'+bytes(rgb)*128*128
    return dict(type='image_url',image_url={'url':'data:image/x-portable-pixmap;base64,'+base64.b64encode(ppm).decode()})


def colors(images):
    question='Name the solid color of each image, in order. Reply with just the color names.'
    messages=[{'role':'user','content':[*images,dict(type='text',text=question)]}]
    body=dict(model='qwen4-35b-a3b',messages=messages,temperature=0,max_tokens=32,reasoning_effort='none',
              chat_template_kwargs={'enable_thinking':False})
    response=call('/v1/chat/completions',body)
    answer=response['choices'][0]['message']['content'].lower()
    print('vision',response['usage'],repr(answer),flush=True)
    return answer


def answer_now():
    c=http.client.HTTPConnection('127.0.0.1', PORT, timeout=90)
    try:
        prompt='Explain a proof of the irrationality of the square root of 2 in one sentence.'
        body=dict(messages=[dict(role='user',content=prompt)],stream=True,temperature=0,
                  reasoning_effort='high',max_tokens=256)
        c.request('POST','/v1/chat/completions',json.dumps(body),
                  {'Content-Type':'application/json','X-Client-Request-ID':'round5-live'})
        res=c.getresponse()
        assert res.status==200,res.status
        signalled=False
        answer=''
        for line in res:
            if not line.startswith(b'data: '): continue
            if b'[DONE]' in line: break
            for choice in json.loads(line[6:])['choices']:
                delta=choice.get('delta',{})
                if (delta.get('reasoning_content') or delta.get('reasoning')) and not signalled:
                    ack=call('/v1/answer_now',dict(request_id='round5-live'))
                    assert ack['object']=='answer_now',ack
                    signalled=True
                answer+=delta.get('content') or ''
        assert signalled and answer.strip(),(signalled,answer)
        print('PASS live Answer Now → final response', flush=True)
    finally:
        c.close()


def test():
    doc=call('/openapi.json')
    assert doc['openapi']=='3.1.0' and doc['servers']==[dict(url='./')]
    assert len(doc['paths'])==28
    (WORK/'openapi.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    assert call('/v1/models')['data'][0]['reasoning']['supported_efforts'][-1]=='xhigh'
    answer_now()
    red=photo([255,0,0])
    blue=photo([0,0,255])
    assert 'red' in colors([red])
    assert 'blue' in colors([blue])
    both=colors([blue,red])
    assert 0<=both.find('blue')<both.find('red'),both
    assert colors([blue,red])==both
    swapped=colors([red,blue])
    assert 0<=swapped.find('red')<swapped.find('blue'),swapped
    def count(images):
        return call('/v1/v1/messages/count_tokens',dict(model='qwen4-35b-a3b',messages=[
            dict(role='user',content=[*images,dict(type='text',text='describe')])]))['input_tokens']
    assert count([red,blue])-count([red])>=64
    call('/pause',{})
    call('/v1/chat/completions',{'messages':[dict(role='user',content='hi')]},503)
    call('/wake',{})
    call('/v1/unload',{})
    call('/v1/load',{})
    assert colors([blue,red])==both
    call('/v1/trace',{})
    call('/sleep',{})
    call('/v1/vram',{'reserve_mib':12288})
    call('/wake',{})
    call('/v1/cache/clear',{})
    print('vision, count, lifecycle passed',flush=True)


def main():
    config=WORK/'config.json'
    config.write_text(json.dumps(dict(version=2,models=[dict(model=os.environ['SF_MODEL'],alias='qwen4-35b-a3b')],
        engine=dict(kv='nvfp4',max_context=8192,max_running=2,vision='dynamic',media_cache=True,video_max_tokens=256,spec=20),
        server=dict(host='127.0.0.1',port=1,session_headers='X-Conversation, X-Workspace',
                    max_payload_mib=64,more_samplers='on',gbnf_grammar='on',allowed_host=['localhost']))))
    def cli(*args):
        return json.loads(subprocess.check_output([EXE,*args],timeout=120))
    assert cli('config','check',config,'--json')['ok']
    assert cli('--gpu-plan')['target']=='sm_121a'
    flags=set(subprocess.check_output([EXE,'--list-flags'],text=True).split())
    assert {'--tfs','--typical','--top-a','--gbnf-grammar','--media-cache','--api-key-file','--mtp-window'}<=flags
    assert 'Direct-Blackwell' in subprocess.check_output([EXE,'--version'],text=True)
    plan=cli('--config',config,'--gpu-plan','--kv-pool','300k','--kv','int8')
    assert plan['kv']=='int8' and plan['kv_bytes']==300000*264*40,plan
    for i,invalid in enumerate([dict(server={'api_key':'invalid'}),dict(engine={'port':9090}),
                                dict(version=1),dict(engine={'kv_pool':'1MB'})]):
        doc=json.loads(config.read_text())
        doc.update(invalid)
        path=WORK/f'invalid-{i}.json'
        path.write_text(json.dumps(doc))
        bad=subprocess.run([EXE,'config','check',path,'--json'],capture_output=True,check=False)
        assert bad.returncode and not json.loads(bad.stdout)['ok'],bad
    probe=cli('doctor','--config',config,'--json')
    assert probe['ok'] and all(probe['sections'].values()),probe
    prompt=WORK/'prompt.txt'
    prompt.write_text('1,2 3')
    sample=cli('--model',os.environ['SF_MODEL'],'--tokens-file',prompt,'--max-new','2','--kv','fp16',
               '--max-context','4096','--max-running','1','--no-warmup','--temperature','0.6',
               '--seed','42','--top-k','16','--dry-multiplier','0.8')
    assert len(sample['tokens'])==2,sample
    with (WORK/'server.log').open('w') as log:
        p=subprocess.Popen([EXE,'serve','--config',config,'--port',str(PORT),'--no-codex-reasoning-file'],
                           stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if p.poll() is not None: raise RuntimeError((WORK/'server.log').read_text()[-1500:])
                try:
                    if call('/health').get('loaded'): break
                except OSError: pass
                time.sleep(.1)
            else: raise TimeoutError('start')
            test()
            from round5_sampling import run
            run(f"http://127.0.0.1:{PORT}")
            if shutil.which('ffmpeg'):
                subprocess.run([sys.executable,'-B',ROOT/'tests/round5_video.py',f'http://127.0.0.1:{PORT}','--generate'], check=True)
            maps=Path(f'/proc/{p.pid}/maps').read_text()
            assert 'libnvidia' not in maps and 'libcuda' not in maps
        finally:
            if p.poll() is None: p.terminate()
            try: p.wait(40)
            except subprocess.TimeoutExpired: p.kill();p.wait()
            assert p.returncode==0,p.returncode

if __name__=='__main__': main()
