import hashlib,json,os,time,uuid
from pathlib import Path
from prepare import read,save
def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':'))

def load_key(key_file=None):
    key=os.environ.get('DEEPSEEK_API_KEY','').strip()
    if key_file:
        value=Path(key_file).read_text().strip()
        if value.startswith('DEEPSEEK_API_KEY='): value=value.split('=',1)[1].strip().strip('\"\'')
        key=value
    if not key or '\n' in key: raise RuntimeError('DEEPSEEK_API_KEY unavailable; no default choice supplied')
    return key

class Client:
    def __init__(self,key,model=None):
        if not key: raise RuntimeError('Missing DeepSeek credential')
        self.key=key
        self.model=model or os.environ.get('DEEPSEEK_MODEL','deepseek-flash')

    def call(self,system,payload,folder,max_tokens):
        import requests
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        request={'model':self.model,'messages':[{'role':'system','content':system},
                    {'role':'user','content':canonical(payload)}],
                 'response_format':{'type':'json_object'},'max_tokens':max_tokens,
                 'thinking':{'type':'enabled'},'reasoning_effort':'high'}
        sha=hashlib.sha256(canonical(request).encode()).hexdigest()
        success=folder/'success.json'
        if success.exists():
            cached=read(success)
            if cached['request_sha256']!=sha: raise RuntimeError('Refusing mismatched cached model result')
            return cached['parsed']
        # A failed call stays failed until an explicit, reviewed repair. No blind retries.
        if list(folder.glob('attempt_*.json')): raise RuntimeError(f'Prior failed/incomplete call requires review: {folder}')
        save(folder/'request.json',request)
        attempt=folder/f'attempt_{uuid.uuid4().hex}.json'
        started=time.time()
        audit={'request_sha256':sha,'started_unix':started,'provider':'DeepSeek',
               'requested_model':self.model,'status':'started'}
        save(attempt,audit)
        try:
            response=requests.post('https://api.deepseek.com/chat/completions',json=request,
                headers={'Authorization':'Bearer '+self.key},timeout=(30,1200),allow_redirects=False)
            raw=response.text.replace(self.key,'[REDACTED]')
            (folder/'response.txt').write_text(raw)
            audit.update(http_status=response.status_code,elapsed_s=time.time()-started)
            if response.status_code!=200: raise RuntimeError(f'DeepSeek HTTP {response.status_code}; response preserved')
            body=json.loads(raw)
            audit.update(actual_model=body.get('model'),response_id=body.get('id'),usage=body.get('usage'))
            choice=body['choices'][0]
            audit['finish_reason']=choice.get('finish_reason')
            if choice.get('finish_reason')!='stop': raise RuntimeError('Incomplete model response')
            parsed=json.loads(choice['message']['content'])
            audit['status']='complete'
            save(attempt,audit)
            save(success,{'request_sha256':sha,'parsed':parsed,'audit':audit})
            return parsed
        except Exception as error:
            audit.update(status='failed',error_type=type(error).__name__,elapsed_s=time.time()-started)
            save(attempt,audit)
            # Exception messages may originate from third-party libraries; do not persist headers/keys.
            raise RuntimeError(f'DeepSeek call failed ({type(error).__name__}); evidence: {folder}') from None
