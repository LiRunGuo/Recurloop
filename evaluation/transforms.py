"""Structural option transformations, gold-independent schedules and explicit guards."""
import re,random,hashlib
PAT=re.compile(r'(?m)(?:^|(?<=Choices: ))([A-Da-d])\.(?:\))? ')
HAZARD=re.compile(r'(?i)\b(?:all|none|both|any) (?:of )?(?:the )?(?:above|below)|\b(?:option|choice|answer)s? [A-D](?:\b|\))|\b[A-D] (?:and|or) [A-D]\b')
def structure(item):
 if 'context_options' in item:return dict(kind='schema',n=len(item['context_options']))
 q=item['query'];choices=item['choices'];n=len(choices);letters=[chr(65+i) for i in range(n)];matches=list(PAT.finditer(q));blocks=[]
 for j in range(len(matches)-n+1):
  seg=matches[j:j+n]
  if [a.group(1).upper() for a in seg]==letters:blocks.append(seg)
 if blocks:
  # The real options are the last complete labelled block before the answer suffix.
  seg=blocks[-1];tail=q[seg[-1].end():];suffix=re.search(r'\n(?:Answer|A):\s*$',tail)
  bodyend=seg[-1].end()+suffix.start() if suffix else len(q)
  bodies=[q[a.end():(seg[i+1].start() if i+1<n else bodyend)].rstrip('\n') for i,a in enumerate(seg)]
  kind='visible_letters' if choices==letters else 'visible_text'
  assert kind=='visible_letters' or [s.strip() for s in bodies]==[s.strip() for s in choices],('text mismatch',bodies,choices)
  return dict(kind=kind,n=n,prefix=q[:seg[0].start()],suffix=q[bodyend:],bodies=bodies,markers=[q[a.start():a.end()] for a in seg],guard=bool(HAZARD.search('\n'.join(bodies))))
 assert choices!=letters,'Unparsed letter options'
 kind='semantic_binary' if set(c.lower() for c in choices) in [{'yes','no'},{'t','f'},{'true','false'}] else 'text_only'
 return dict(kind=kind,n=n)
def schedule(label,index,n,rotation):
 p=list(range(n));seed=int.from_bytes(hashlib.sha256(f'option-order-v1:{label}:{index}'.encode()).digest()[:8],'little');random.Random(seed).shuffle(p)
 return p[rotation%n:]+p[:rotation%n]
def transform(item,label,index,rotation):
 s=structure(item);n=s['n'];x=dict(item);p=schedule(label,index,n,rotation)
 if label=='boolq':
  p=[0,1] if rotation==0 else [1,0];x['query']=item['query']+'\nChoices:\nA. '+item['choices'][p[0]]+'\nB. '+item['choices'][p[1]];x['choices']=['A','B'];x['gold']=p.index(item['gold']);return x,p,'binary_letter_mapping_boolq_v1'
 if s.get('guard'):return x,list(range(n)),'fixed_semantic_reference_guard'
 if s['kind'].startswith('visible'):
  # Position markers stay fixed; whole answer bodies move.
  x['query']=s['prefix']+'\n'.join(s['markers'][j]+s['bodies'][i] for j,i in enumerate(p))+s['suffix']
  x['choices']=item['choices'][:] if s['kind']=='visible_letters' else [item['choices'][i] for i in p]
  x['gold']=p.index(item['gold']);return x,p,s['kind']
 if s['kind']=='semantic_binary':
  # A new answer-letter protocol, explicitly separated from original word likelihood.
  x['query']=item['query']+'\nSelect the answer using its option letter.\nChoices:\n'+'\n'.join(chr(65+j)+'. '+item['choices'][i] for j,i in enumerate(p))
  x['choices']=[chr(65+j) for j in range(n)];x['gold']=p.index(item['gold']);return x,p,'binary_letter_mapping'
 return x,list(range(n)),s['kind']
