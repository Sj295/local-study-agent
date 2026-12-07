import json, time, urllib.request
from pathlib import Path
BASE='http://127.0.0.1:11435'
def api(path, body=None):
    req=urllib.request.Request(BASE+path, data=json.dumps(body).encode() if body is not None else None, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r: return json.load(r)
rows=[]
for i in range(10):
    structured=i>=5
    prompt=(f'只返回JSON，包含steps数组，数组包含3个字符串。任务：检索课程资料，整理主题{i}的复习提纲并导出。' if structured else f'根据资料回答问题并引用[资料1]，不要使用外部知识。资料1：实验组{i}共有{10+i}名学生，其中{3+i}人完成练习。问题：多少人未完成练习？')
    body={'model':'qwen3:4b','messages':[{'role':'user','content':prompt}],'think':False,'stream':False,'options':{'num_ctx':4096,'num_predict':256,'temperature':0},'keep_alive':'5m'}
    if structured: body['format']={'type':'object','properties':{'steps':{'type':'array','items':{'type':'string'},'minItems':3,'maxItems':3}},'required':['steps']}
    start=time.monotonic()
    r=api('/api/chat',body)
    content=r['message']['content']
    try: ok=len(json.loads(content)['steps'])==3 if structured else ('7' in content and '[资料1]' in content)
    except Exception: ok=False
    row={'id':i,'kind':'structured_plan' if structured else 'grounded_qa','elapsed_seconds':time.monotonic()-start,'check_passed':ok,'response':content,'eval_count':r.get('eval_count'),'tokens_per_second':r.get('eval_count',0)/(r.get('eval_duration',1)/1e9),'load_seconds':r.get('load_duration',0)/1e9}
    rows.append(row)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    Path('reports/local_probe.json').write_text(json.dumps({'note':'10-case smoke probe; automated checks only, not full Agent evaluation','models':api('/api/tags'),'running':api('/api/ps'),'results':rows},ensure_ascii=False,indent=2))
for i in range(5):
    tool={'type':'function','function':{'name':'search_documents','description':'检索本地课程资料','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query']}}}
    messages=[{'role':'user','content':f'请先调用检索工具查找主题：Transformer注意力机制{i}，不要直接回答。'}]
    start=time.monotonic()
    body={'model':'qwen3:4b','messages':messages,'tools':[tool],'think':False,'stream':False,'options':{'num_ctx':4096,'num_predict':256,'temperature':0}}
    r=api('/api/chat',body)
    calls=r['message'].get('tool_calls',[])
    ok=bool(calls) and all(c['function']['name']=='search_documents' and isinstance(c['function'].get('arguments',{}).get('query'),str) for c in calls)
    row={'id':10+i,'kind':'native_tool_selection','elapsed_seconds':time.monotonic()-start,'check_passed':ok,'response':r['message'],'eval_count':r.get('eval_count'),'tokens_per_second':r.get('eval_count',0)/(r.get('eval_duration',1)/1e9)}
    rows.append(row)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    Path('reports/local_probe.json').write_text(json.dumps({'note':'15-case smoke probe; automated checks only; tool selection does not measure full execution','models':api('/api/tags'),'running':api('/api/ps'),'results':rows},ensure_ascii=False,indent=2))
api('/api/generate',{'model':'qwen3:4b','keep_alive':0})
