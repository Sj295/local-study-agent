import json,time,urllib.request
from pathlib import Path
out=[]
for i in range(5):
 body={'model':'qwen3:4b','messages':[{'role':'system','content':'只输出最终答案的JSON，不解释思考过程。'},{'role':'user','content':f'资料1：共有{10+i}人，其中{3+i}人完成练习。未完成多少人？输出remaining和source，source必须为资料1。'}],'format':{'type':'object','properties':{'remaining':{'type':'integer'},'source':{'type':'string'}},'required':['remaining','source']},'think':False,'stream':False,'options':{'num_ctx':4096,'num_predict':256,'temperature':0}}
 start=time.monotonic()
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11435/api/chat',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=180) as r: data=json.load(r)
 try: parsed=json.loads(data['message']['content']); ok=parsed=={'remaining':7,'source':'资料1'} and data.get('done_reason')!='length'
 except Exception: ok=False
 out.append({'id':i,'elapsed_seconds':time.monotonic()-start,'passed':ok,'raw':data})
 Path('reports/structured_qa_probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
 print(i,ok,flush=True)
