#!/usr/bin/env python3
"""Thirteen real loopback API tool checks. No agent CLIs or shell execution.

The first eleven cases are the repository's existing live HTTP fixtures. The
last two validate the equivalent read-tool round trips via Anthropic Messages
and OpenAI Responses. Only a fixed path is read, after checking the model's
arguments. The model cannot choose an executable or a file.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import verify_live_agent_tools as api
from round3_server import ALIAS, M5, OUT, ROOT, check, read, server, write

TARGET = ROOT/'Makefile'


def messages_read():
    path = str(TARGET)
    read = dict(name='Read', description='Read the first line of the given file.',
                input_schema=dict(type='object', properties={'file_path':{'type':'string'}},
                                  required=['file_path'], additionalProperties=False))
    prompt = f'Use Read with file_path exactly {path} and return its first line verbatim.'
    history = [{'role':'user', 'content':prompt}]
    body = dict(api.BASE, messages=history, stream=True, tools=[read], thinking={'type':'disabled'},
                tool_choice={'type':'tool', 'name':'Read'})
    blocks, calls = api.anthropic(body)
    call, = calls
    check(call['name']=='Read' and call['input']=={'file_path':path}, call)
    expected = TARGET.read_text().splitlines()[0]
    history += [{'role':'assistant', 'content':blocks},
                {'role':'user', 'content':[dict(type='tool_result', tool_use_id=call['id'],
                                                content=expected, is_error=False)]}]
    final, calls = api.anthropic(dict(body, tool_choice={'type':'none'}))
    check(not calls and expected in ''.join(b.get('text','') for b in final), final)


def responses_read():
    text = 'Use read_file with path exactly Makefile. Return the first line verbatim.'
    tool = dict(type='function', name='read_file', description='Read the first line of a file in this project.',
                parameters=dict(type='object', properties={'path':{'type':'string'}},
                                required=['path'], additionalProperties=False))
    body = dict(model=ALIAS, stream=True, store=True, temperature=0, input=text, max_output_tokens=512,
                reasoning={'effort':'none'}, tools=[tool], tool_choice={'type':'function','name':'read_file'})
    first = api.response_turn(body)
    call, = [x for x in first['output'] if x['type']=='function_call']
    check(call['name']=='read_file' and json.loads(call['arguments'])=={'path':'Makefile'}, call)
    expected = TARGET.read_text().splitlines()[0]
    output = [dict(type='function_call_output',call_id=call['call_id'],output=expected)]
    final = api.response_turn(dict(body, input=output, previous_response_id=first['id'], tool_choice='none'))
    answer = ''.join(p.get('text','') for item in final['output'] for p in item.get('content',[]))
    check(final['id']!=first['id'] and expected in answer, final)


TESTS = dict(endpoints=api.endpoints, messages=lambda:api.messages_loop(False),
             messages_stream=lambda:api.messages_loop(True), thinking=lambda:api.messages_loop(True,True),
             parallel=api.parallel, edit=api.edit, typed=api.typed, chat=lambda:api.chat_loop(False),
             chat_stream=lambda:api.chat_loop(True), responses=lambda:api.responses_loop(False),
             apply_patch=lambda:api.responses_loop(True), messages_read=messages_read,
             responses_read=responses_read)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['direct','cuda'],default='direct')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--spec', type=int, help='Override the archived tree budget')
    parser.add_argument('--chain', type=int, help='Override the archived chain depth')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/f'tools-{args.backend}.json'
    if path.exists():
        raise FileExistsError(path)
    results = {}
    flags = read(M5/'blackwell-resources.json')['server_args']
    if args.spec is not None:
        flags[flags.index('--spec')+1] = str(args.spec)
    if args.chain is not None:
        flags[flags.index('--spec-chain')+1] = str(args.chain)
    with server('tools-'+args.backend, args.backend, flags=flags) as (base, meta, log):
        api.HOST = base
        api.API_KEY = 'local'
        for name, run in TESTS.items():
            start = monotonic()
            try:
                run()
                results[name] = dict(passed=True, seconds=monotonic()-start)
            except Exception as exc:
                results[name] = dict(passed=False, seconds=monotonic()-start,
                                     reason=f'{type(exc).__name__} {exc}'[:600])
            print(name,results[name],flush=True)
    write(path,dict(checks=results, metadata=meta,
                    scope='11 archived HTTP cases and 2 loopback file-read equivalents, no external agent CLIs'))
    passed = sum(r['passed'] for r in results.values())
    print(f'{passed}/{len(TESTS)} tool checks passed')
    return int(passed!=len(TESTS))


if __name__=='__main__':
    raise SystemExit(main())
