#!/usr/bin/env python3
"""Multiple-choice test, no thinking, temperature 0. usage: run.py PORT OUT.jsonl WORKERS"""
import json,sys,re,time,urllib.request,pathlib
from concurrent.futures import ThreadPoolExecutor
port,out,w=sys.argv[1],sys.argv[2],int(sys.argv[3])
Q=[json.loads(l) for l in open(pathlib.Path(__file__).parent/'questions.jsonl')]
def run(x):
    p=x['q']+'\n\n'+'\n'.join(f'{a}. {o}' for a,o in zip('ABCD',x['opts']))+'\n\nChỉ trả lời bằng một chữ cái: A, B, C hoặc D.'
    b=dict(messages=[dict(role='user',content=p)],temperature=0,max_tokens=12,chat_template_kwargs=dict(enable_thinking=False))
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900))
    t=r['choices'][0]['message'].get('content') or ''; m=re.search(r'(?<![A-Za-zÀ-ỹ])([ABCD])(?![A-Za-zÀ-ỹ])',t)
    return dict(id=x['id'],set=x['set'],regional=x.get('regional'),ans=x['ans'],pred=m and m.group(1),raw=t)
t=time.time()
with ThreadPoolExecutor(w) as ex: R=list(ex.map(run,Q))
open(out,'w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in R))
for s in('include','belebele'):
    y=[r for r in R if r['set']==s];print(s,len(y),'acc',round(100*sum(r['pred']==r['ans'] for r in y)/len(y),1),'unparsed',sum(r['pred'] is None for r in y))
print('sec',round(time.time()-t))
