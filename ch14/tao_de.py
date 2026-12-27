"""Build questions.jsonl from the raw files downloaded with curl."""
import json
from collections import Counter
L='ABCD';o=[]
a=[x['row'] for k in range(0,600,100) for x in json.load(open(f'mcq/raw/inc_{k}.json'))['rows']];print(a[0])
for i,r in enumerate(a): o.append(dict(id=f'inc{i}',set='include',subject=r.get('subject'),domain=r.get('domain'),regional=r.get('regional_feature'),q=r['question'],opts=[r.get('option_a') or r['choices'][0],r.get('option_b') or r['choices'][1],r.get('option_c') or r['choices'][2],r.get('option_d') or r['choices'][3]],ans=L[int(r['answer'])]))
b=[json.loads(l) for l in open('mcq/raw/bel.jsonl')];print({k:str(v)[:120] for k,v in b[0].items()})
for i,r in enumerate(b): o.append(dict(id=f'bel{i}',set='belebele',q=r['flores_passage']+'\n\n'+r['question'],opts=[r[f'mc_answer{k}'] for k in(1,2,3,4)],ans=L[int(r['correct_answer_num'])-1]))
open('mcq/questions.jsonl','w').write(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in o))
print(len(o),Counter(x['set'] for x in o),Counter(x['ans'] for x in o),Counter(x.get('domain') for x in o),Counter(x.get('regional') for x in o))
