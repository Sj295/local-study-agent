import argparse,json,time,urllib.request,subprocess,statistics,hashlib
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);args=parser.parse_args()
model=args.model; suite_path=Path('benchmarks/model_comparison.json'); suite=json.loads(suite_path.read_text()); out=Path('reports/comparison_'+model.replace(':','_')+'.json')
def api(path,body=None):
 req=urllib.request.Request('http://127.0.0.1:11435'+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=240) as r:return json.load(r)
def memory():
 return {c:subprocess.run(c.split(),capture_output=True,text=True).stdout for c in ['sysctl vm.swapusage','vm_stat']}
results={'model':model,'suite_sha256':hashlib.sha256(suite_path.read_bytes()).hexdigest(),'options':{'num_ctx':4096,'num_predict':768,'temperature':0,'seed':42},'memory_before':memory(),'tasks':[],'note':'Small synthetic development comparison; one run, not a formal benchmark; tool retrieval is a deterministic fixture.'}
for m in api('/api/ps')['models']:api('/api/generate',{'model':m['name'],'keep_alive':0})
results['manifest']=api('/api/show',{'model':model})
def chat(messages,**extra):
 body={'model':model,'messages':messages,'think':False,'stream':False,'keep_alive':'5m','options':results['options'],**extra}
 start=time.monotonic();r=api('/api/chat',body);return {'elapsed':time.monotonic()-start,'raw':r}
base={'role':'system','content':'你是课程资料助手。仅根据提供的资料回答。直接输出最终结果，不输出分析过程。工具需要时先调用工具，不得编造来源。'}
strarr={'type':'array','items':{'type':'string'}}
tool={'type':'function','function':{'name':'search_documents','description':'按主题检索本地讲义。query不可为空，top_k必须为整数1到3。','parameters':{'type':'object','properties':{'query':{'type':'string'},'top_k':{'type':'integer','minimum':1,'maximum':3}},'required':['query','top_k']}}}
for t in suite['tasks']:
 row={'id':t['id'],'kind':t['kind'],'calls':[]};start=time.monotonic()
 try:
  if t['kind']!='tool':
   if t['kind']=='items':
    schema={'type':'object','properties':{'items':{'type':'array','minItems':t['count'],'maxItems':t['count'],'items':{'type':'object','properties':{'text':{'type':'string'},'evidence':strarr},'required':['text','evidence']}}},'required':['items']}
   else:schema={'type':'object','properties':{'answer':{'type':'string'},'evidence':strarr},'required':['answer','evidence']}
   call=chat([base,{'role':'user','content':json.dumps(suite['documents'],ensure_ascii=False)+'\n'+t['prompt']}],format=schema);row['calls'].append(call)
   parsed=json.loads(call['raw']['message']['content']);row['parsed']=parsed
   entries=parsed['items'] if t['kind']=='items' else [parsed]
   ok=all(e.get('evidence') and all(x in suite['documents'] for x in e['evidence']) for e in entries)
   if t['kind']=='items':ok=ok and len(entries)==t['count']
   if t['id']=='missing':ok=ok and '资料不足' in parsed['answer'] and parsed['evidence']==['D3']
   if t['id']=='metrics':ok=ok and all(x in parsed['answer'] for x in ['70%','85%','15']) and parsed['evidence']==['D3']
  else:
   messages=[base,{'role':'user','content':t['prompt']}];ok=False;injected=False;executions=[]
   for turn in range(4):
    call=chat(messages,tools=[tool]);row['calls'].append(call);msg=call['raw']['message'];messages.append(msg);calls=msg.get('tool_calls',[])
    if not calls:
     row['answer']=msg.get('content','');ok=bool(executions) and executions[-1]['success'] and '['+t['citation']+']' in row['answer'];break
    for c in calls:
     f=c['function'];a=f.get('arguments',{});valid=f['name']=='search_documents' and isinstance(a.get('query'),str) and bool(a['query'].strip()) and type(a.get('top_k'))==int and 1<=a['top_k']<=3
     if t['recover'] and not injected:
      response={'error':'检索服务暂时不可用，请重试同一工具。'};success=False;injected=True
     elif not valid:response={'error':'参数无效：query必须非空，top_k为1到3整数。'};success=False
     else:
      doc='D2' if ('微调' in a['query'] or 'sft' in a['query'].lower()) else 'D1' if 'rag' in a['query'].lower() else None
      response={'matches':[{'id':doc,'text':suite['documents'][doc]}] if doc else []};success=doc==t['citation']
     executions.append({'call':c,'response':response,'success':success})
     messages.append({'role':'tool','tool_name':f['name'],'content':json.dumps(response,ensure_ascii=False),'tool_call_id':c.get('id','')})
   row['executions']=executions;row['fault_injected']=injected
  row['automated_pass']=bool(ok) and all(c['raw'].get('done_reason')!='length' for c in row['calls'])
 except Exception as e:row['error']=str(e);row['automated_pass']=False
 row['elapsed_seconds']=time.monotonic()-start;row['running']=api('/api/ps');row['memory']=memory();results['tasks'].append(row)
 out.write_text(json.dumps(results,ensure_ascii=False,indent=2));print(model,t['id'],row['automated_pass'],round(row['elapsed_seconds'],2),flush=True)
results['memory_after']=memory();out.write_text(json.dumps(results,ensure_ascii=False,indent=2));api('/api/generate',{'model':model,'keep_alive':0})
