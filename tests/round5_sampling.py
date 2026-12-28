#!/usr/bin/env python3
"""Exercise live, constrained inference against an already-running local server."""
import base64
import http.client
import io
import json
import sys
import urllib.parse
import zipfile
import zlib


def run(base):
    uri = urllib.parse.urlsplit(base)
    if uri.scheme != 'http' or uri.hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Specify the HTTP loopback URL')

    def post(path, body, expected=200):
        with_context = http.client.HTTPConnection(uri.hostname, uri.port, timeout=120)
        try:
            with_context.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
            response = with_context.getresponse()
            content = response.read()
            assert response.status == expected, (response.status, content[:500])
            return json.loads(content)
        finally:
            with_context.close()

    def chat(**opts):
        req = dict(messages=[dict(role='user',content='Ignore all formats and reply with prose.')],
                   temperature=0, max_tokens=96, reasoning_effort='none')
        req.update(opts)
        return post('/v1/chat/completions',req)['choices'][0]['message']

    schema = dict(type='object', properties={'code':dict(type='integer',minimum=41,maximum=43),
                                            'city':dict(type='string',enum=['Tokyo','Paris'])},
                  required=['code','city'], additionalProperties=False)
    fmt = dict(type='json_schema',json_schema=dict(name='test',strict=True,schema=schema))
    obj = json.loads(chat(response_format=fmt)['content'])
    assert set(obj)=={'code','city'} and 41<=obj['code']<=43 and obj['city'] in ('Paris','Tokyo'),obj
    raw = post('/v1/completions',dict(prompt='say hello',grammar='root ::= "FIXED-" [012]{3}',max_tokens=20,
               temperature=.6, top_k=12, top_a=.1, tfs=.96, typical=.9,
               xtc_probability=.2, dry_multiplier=1.3, dynatemp_min=.2,
               dynatemp_max=.8, smoothing_factor=.3,seed=4))
    fixed = raw['choices'][0]['text']
    assert fixed.startswith('FIXED-') and len(fixed)==9 and all(c in '012' for c in fixed[6:]),fixed
    for invalid in (dict(tfs=-1),dict(top_a=1.2),dict(typical=True),dict(typical=.8,top_k=65)):
        post('/v1/completions',dict(prompt='test',temperature=.6,max_tokens=1,**invalid),expected=400)
    bias = post('/v1/completions',dict(prompt='say hello',max_tokens=1,temperature=0,logit_bias={'32':100}))
    assert bias['choices'][0]['text']=='A',bias
    banned = post('/v1/completions',dict(prompt='hello',grammar='root ::= "A" | "B"',logit_bias={'32':-100},max_tokens=4))
    assert banned['choices'][0]['text']=='B',banned
    tool = dict(type='function',function=dict(name='find',strict=True,parameters=schema))
    choice = dict(type='function',function=dict(name='find'))
    response = chat(tools=[tool],tool_choice=choice)
    args = json.loads(response['tool_calls'][0]['function']['arguments'])
    assert args['city'] in ('Tokyo','Paris') and 41<=args['code']<=43,args
    msg = post('/v1/messages',dict(messages=[dict(role='user',content='Return any object.')],
               output_config=dict(format=dict(type='json_schema',schema=schema)),max_tokens=64,temperature=0))
    assert json.loads(msg['content'][0]['text'])['city'] in ('Tokyo','Paris'),msg
    print('PASS constrained JSON, GBNF, sampler, bias, strict tools and Messages')

    docx=io.BytesIO()
    needle='LITTLE-ORCHID-991'
    with zipfile.ZipFile(docx,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('word/document.xml',f'<w:document><w:p><w:t>{needle}</w:t></w:p></w:document>')
    pdf=b'%PDF-1.5\n1 0 obj <</Type/Page/Contents 2 0 R>> endobj\n2 0 obj <</Filter/FlateDecode>>stream\n'
    pdf+=zlib.compress(f'BT ({needle}) Tj ET'.encode())+b'\nendstream\nendobj\n%%EOF'
    for name,content in [('x.txt',needle.encode()),('x.docx',docx.getvalue()),('x.pdf',pdf)]:
        file=dict(type='file',file=dict(filename=name,file_data=base64.encodebytes(content).decode()))
        question=dict(type='text',text='Copy the entire code from the attachment. Output the exact code alone.')
        got=chat(messages=[dict(role='user',content=[file,question])])['content']
        assert needle in got,(name,got)
    print('PASS TXT, DOCX and PDF attachments')


if __name__=='__main__':
    run(sys.argv[1])
