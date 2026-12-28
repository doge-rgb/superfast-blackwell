#!/usr/bin/env python3
"""Rebuild Round 5 results from the captured Direct and historical HTTP samples."""
import argparse
from pathlib import Path
from statistics import geometric_mean, mean, median

import report_1m
from bench_1m_vs_basalt import COLD
from round3_m5 import validate as m5_validate
from round3_paired import BASELINE, NAMES, validate
from round3_report import M5_LABELS, table, verify_resources
from round3_server import OUT, ROOT, TAG, check, read, write
from round4_report import METRICS, load

HERE = ROOT / 'bench/results/round5'
NAMES_ZH = dict(story='故事创作', short_chat='简短对话', rename='代码重命名', refactor='代码重构',
                python='Python', long_code='长代码', structured_json_sql='JSON / SQL', reasoning='推理')


def paired(root):
    direct = read(root/'ab-direct.json')
    binary = verify_resources(root, 'ab-direct', direct['metadata'], 'direct')
    requests = validate(direct)
    basalt = read(BASELINE)['runs']['basalt_multi']
    basalt = dict(basalt, single={k:basalt['single'][k] for k in NAMES})
    pairs = {'basalt':report_1m.compare(requests, validate(basalt))}
    for leg in ('ab-cuda', 'ba-cuda'):
        pairs[leg] = report_1m.compare(requests, validate(read(OUT/'paired'/f'{leg}.json')))
    history = read(OUT/'paired/comparison.json')
    means = history['means']
    check(all(history['accuracy'][leg]==5 for leg in ('ab-cuda','ba-cuda')), 'CUDA accuracy changed')
    check(sum(row['passed'] for row in basalt['accuracy'])==5, 'Basalt accuracy changed')
    samples = [direct, means['cuda'], means['basalt']]
    tools = read(root/'tools-direct.json')
    check(tools['metadata']['binary_sha256'] == binary, 'different tool binary')
    accuracy = sum(r['passed'] for r in direct['accuracy'])
    passed = sum(r['passed'] for r in tools['checks'].values())
    check(accuracy == 5 and passed == len(tools['checks']) == 13, 'accuracy or tool failure')
    for leg in ('ab-cuda','ba-cuda'):
        check(pairs[leg]['same_output_sha256']==len(requests)==137, f'{leg} output mismatch')
    result = dict(binary=binary, matched=pairs, accuracy=accuracy, tools=passed,
                  geomean=[r['geomean_e2e'] for r in samples], concurrency={})
    check(abs(result['geomean'][0]-report_1m.cold_summary(direct,COLD)['geomean_e2e'])<1e-7,
          'invalid cold geomean')
    for c,b in direct['batch'].items():
        result['concurrency'][c] = dict(ttft_ms=median(x['ttft_ms'] for x in b['requests']),
                                      e2e=[r['batch'][c]['wall_tps'] for r in samples])
    def render(zh):
        rows = [('单流首次请求几何平均 E2E, tok/s' if zh else 'Cold C1 geomean E2E, tok/s',
                 result['geomean'], True)]
        for key in COLD:
            title = NAMES_ZH[key] if zh else key.replace('_',' ').capitalize().replace('json sql','JSON / SQL')
            for metric, suffix, faster in [('e2e_tps',' E2E, tok/s',True), ('ttft_ms',' TTFT, ms',False)]:
                if faster or key in ('story','short_chat','rename'):
                    rows.append((title+suffix,[r['single'][key][metric] for r in samples],faster))
        for c,b in result['concurrency'].items():
            rows.append((f'C={c} E2E, tok/s',b['e2e'],True))
        rows.append(('启动至就绪, s' if zh else 'Startup, s',[r['ready_s'] for r in samples],False))
        block = table(['场景' if zh else 'Workload','Direct R5','CUDA Graph','Basalt 0.10.0',
                       '加速比（CUDA / Basalt）' if zh else 'Speedup vs CUDA / Basalt'], rows)
        block += '| '+('确定性准确率' if zh else 'Accuracy')+' | 5/5 | 5/5 | 5/5 | — |\n'
        block += '| '+('工具调用验收' if zh else 'Agent tool calls')+' | 13/13 | — | — | — |\n'
        return block
    return result, render


def cross_device(root, binary):
    history = read(OUT/'m5/comparison.json')
    result = dict(tag=TAG, matched={}, batches={})
    for suite in ('portable','c16'):
        path = root/'m5'/f'direct-{suite}.json'
        meta = read(root/'m5'/f'{suite}.resources.json')
        check(verify_resources(root/'m5',suite,meta,'direct') == binary, 'different M5 server binary')
        result['matched'][suite] = m5_validate(path,suite)
        check(meta['pairings']==result['matched'][suite] and meta['tag']==TAG,'M5 plan changed')
        for key,b in read(path)['batches'].items():
            old = history['batches'][key]
            result['batches'][key] = dict(
                e2e=[b['wall_tps']]+[old[x]['wall_tps'] for x in M5_LABELS[1:]],
                ttft_ms=[b['median_ttft_s']*1000]+[old[x]['ttft_ms'] for x in M5_LABELS[1:]])
    def render(zh):
        rows = []
        def generation(title, keys, ttft=True):
            for metric,suffix in [('e2e',' E2E, tok/s'),('ttft_ms',' TTFT, ms')]:
                if metric=='ttft_ms' and not ttft:
                    continue
                values = [median(result['batches'][k][metric][i] for k in keys) for i in range(4)]
                rows.append((title+suffix,values,metric=='e2e'))
        for k in ['llm/C1','sf/C1']:
            generation(k,[k])
        generation('Story ×3',[f'sf/story/{i}' for i in (1,2,3)])
        generation('Code Rename · 首次' if zh else 'Code Rename · first',['sf/code/1'])
        generation('Code Rename · 重复' if zh else 'Code Rename · repeat',['sf/code/2'],False)
        for f in ('llm','sf'):
            for c in (2,4,8,16):
                k=f'{f}/C{c}'
                generation(k,[k],False)
        return table(['场景' if zh else 'Workload','Direct R5','CUDA 8d73939','M5 MLX-8bit','M5 BF16 LL12',
                      '加速比（CUDA / 8-bit / BF16）' if zh else 'Speedup vs CUDA / 8-bit / BF16'], rows)
    return result, render


def step_metrics(root, binary):
    # The dedicated single-stream pass preserves server predicted_ms. Do not
    # divide the network client's elapsed time by the server's step count.
    output = {}
    lines = []
    for suite,title in [('paired','HTTP 单流'),('portable','跨设备协议的单流子集'),('decode','进程内 Decode')]:
        final = root/'preflight' if suite=='decode' else root/'after'
        dirs = [root/'before', final, root/'reverse/after', root/'reverse/before']
        runs = [load(d,suite) for d in dirs]
        check(all(list(r)==list(runs[0]) for r in runs), 'workload changed')
        if suite=='decode':
            metadata = [read(d/'decode-trace.json') for d in dirs]
        else:
            metadata = [read(d/f'{suite}.json')['metadata'] for d in dirs]
            check(all(r['binary_sha256']==binary for r in metadata[1:3]), 'server changed')
            flags = metadata[0]['server_args'].copy()
            for r,cap in zip(metadata,['12','20','20','12'],strict=True):
                flags[flags.index('--spec')+1]=cap
                check(flags==r['server_args'] and not r['switches'], 'inconsistent server settings')
        ids = [r['binary_sha256'] for r in metadata]
        check(ids[0]==ids[3] and ids[1]==ids[2] and ids[0]!=ids[1], 'changed binary '+suite)
        lines += ['### '+title,'','| 场景 | E2E, tok/s | TTFT, ms | ms/步 | 词元/步 | E2E 变化 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        data = output[suite] = {}
        for key in runs[0]:
            fields=['prompt_tokens','completion_tokens','output_sha256']
            fields += ['key','finish_reason'] if suite=='decode' else ['request_sha256','cached_tokens','finish']
            for field in fields:
                check(all(r[key][field]==runs[0][key][field] for r in runs),f'{key}: {field} changed')
            old,new = [{metric:mean(runs[i][key][metric] for i in indexes) for metric in METRICS}
                       for indexes in ((0,3),(1,2))]
            values = dict(before=old,after=new)
            values['speedup'] = new['e2e']/old['e2e']
            data[key] = values
            if key=='warmup':
                continue
            cells = [key] + [f'{old[k]:.2f} → {new[k]:.2f}' for k in METRICS]
            lines.append('| '+' | '.join(cells+[f"{values['speedup']-1:+.2%}"])+' |')
        lines.append('')
        if suite=='paired':
            a,b = (geometric_mean(data[k][leg]['e2e'] for k in COLD) for leg in ('before','after'))
            output['order'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
            labels = ['R4','R5','R5','R4']
            details = ' → '.join(f'{name} {score:.2f}' for name,score in zip(labels,output['order'],strict=True))
            lines += [f'四次单流几何平均依次为 {details} tok/s。','']
            output['geomean']=[a,b]
            lines += [f'八个首次请求的几何平均为 {a:.2f} → {b:.2f} tok/s（{b/a-1:+.2%}）。','']
    return output,lines


def update(path, key, generated, save):
    start = '<!-- round5-'+key+' -->'
    end = '<!-- /round5-'+key+' -->'
    old = path.read_text()
    check(old.count(start)==old.count(end)==1, path)
    new = old.split(start)[0]+start+'\n\n'+generated.strip()+'\n\n'+end+old.split(end)[1]
    if save:
        path.write_text(new)
    else:
        check(old==new, f'stale {key} table in {path.name}')


def report(root,save):
    p,paired_table = paired(root)
    m,m5_table = cross_device(root,p['binary'])
    result = dict(paired=p,m5=m)
    print('Cold C1 geomean, tok/s (Direct, CUDA, Basalt)',p['geomean'])
    if root.resolve()!=HERE:
        check(not save,'only archived measurements can update the READMEs')
        print(paired_table(False),m5_table(False))
        return
    compatibility = read(root/'compatibility.json')
    check(compatibility['binary_sha256']==p['binary'], 'different CLI binary')
    artifacts = read(root/'validation.json')['artifacts']
    check(artifacts['superfast']['sha256']==p['binary'], 'different tested server binary')
    check(artifacts['superfast-bench']['sha256']==read(root/'decode-trace.json')['binary_sha256'],
          'different tested decoder binary')
    pre = read(root/'preflight/ab-direct.json')
    result['preflight'] = dict(binary=pre['metadata']['binary_sha256'],geomean=pre['geomean_e2e'])
    result['steps'],lines = step_metrics(root,result['preflight']['binary'])
    result['release_matches'] = report_1m.compare(validate(pre), validate(read(root/'ab-direct.json')))
    check(result['release_matches']['same_output_sha256']==137,'preflight and release outputs differ')
    a0 = load(root/'preflight','decode')
    a1 = load(root,'decode')
    result['decode'] = dict(binary=read(root/'decode-trace.json')['binary_sha256'], cases={})
    lines += ['### 最终构建的进程内 Decode','',
              '下列五题在扩展服务功能合入后重跑。输出 token ID 均与前述对照版一致。','',
              '| 场景 | E2E, tok/s | Decode, tok/s | TTFT, ms | ms/步 | 词元/步 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,row in a1.items():
        check(all(a0[name][k]==row[k] for k in ['key','completion_tokens','output_sha256']),name)
        values=[row[k] for k in ('e2e','decode_tok_s','ttft_ms','ms_per_step','tokens_per_step')]
        result['decode']['cases'][name] = {k:row[k] for k in (*METRICS,'decode_tok_s')}
        lines.append('| '+name+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines.append('')
    a,b = result['steps']['geomean']
    summary = (f"完整 HTTP 套件的八项单流首次请求几何平均为 **{p['geomean'][0]:.2f} tok/s**，"
               f"相当于归档 CUDA Graph 的 {p['geomean'][0]/p['geomean'][1]:.3f} 倍和 Basalt 的 "
               f"{p['geomean'][0]/p['geomean'][2]:.3f} 倍。扩展服务功能前的单流正反序复测中，Round 4 与 Round 5 分别为 "
               f"{a:.2f} 和 {b:.2f} tok/s（{b/a-1:+.2%}）。")
    update(ROOT/'docs/round5.md','summary',summary,save)
    lines += ['### 并发吞吐与首词延迟','',
              '| 并发 | Direct E2E, tok/s | TTFT 中位数, ms | CUDA E2E, tok/s | Basalt E2E, tok/s |',
              '| ---: | ---: | ---: | ---: | ---: |']
    for c,b in p['concurrency'].items():
        d,u,base=b['e2e']
        lines.append(f"| {c} | {d:.2f} | {b['ttft_ms']:.2f} | {u:.2f} | {base:.2f} |")
    lines += ['','### M5 Max 同协议对比','',m5_table(True)]
    for zh in (False,True):
        path=ROOT/('README.zh-CN.md' if zh else 'README.md')
        update(path,'paired',paired_table(zh),save)
        update(path,'m5',m5_table(zh),save)
    update(ROOT/'docs/round5.md','detail','\n'.join(lines),save)
    if save:
        write(root/'comparison.json',result)
    else:
        check(read(root/'comparison.json')==result,'stale comparison.json')
    print('Checked 137 paired and 77 M5 requests, 5 accuracy checks, 13 tool checks and four passes over 23 step traces.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=HERE)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    report(args.out,args.write)
