"""Real HTTP integration tests plus Streamlit AppTest against the live API."""
import sys,json,hashlib,tempfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import requests
from application.client import chat
from application.inference import accepted,ModelStore,REJECTION
from streamlit.testing.v1 import AppTest
OUT=ROOT/'application/test_results'; URL='http://127.0.0.1:8000'
records=[]
def request(label,payload,status=200,endpoint='/chat'):
    r=requests.post(URL+endpoint,json=payload,timeout=30)
    assert r.status_code==status,(label,r.status_code,r.text)
    data=r.json();records.append(dict(case=label,http_status=r.status_code,response=data))
    if status==200:
        assert len(data['top3'])==3
        assert data['accepted']==(data['confidence']>=data['threshold'])
        assert data['threshold']==({'distilbert':.844,'baseline':.269}[data['model']])
        if not data['accepted']:assert data['reply']==REJECTION
    return data
assert requests.get(URL+'/health').json()['status']=='ok'
assert len(requests.get(URL+'/models').json()['models'])==2
assert requests.get('http://127.0.0.1:8501/_stcore/health').status_code==200
for model in ['distilbert','baseline']:
    for label,text in [('known','Hello, how are you?'),('paraphrase','Hi there'),('low_confidence','zxqv blorp 9283'),('unknown','Explain quantum entanglement'),('high_confidence_error','what time is it in phoenix'),('oos_false_accept','give me the weather forecast for today'),('long_valid','hello '*250)]:
        request(label,dict(text=text,model=model))
request('default_model',{'text':'Hello'},endpoint='/predict')
for text in ['', '   ', 'a'*2001,123,None,'hello\x00']:
    request('invalid_input',{'text':text},422)
request('invalid_model',{'text':'hi','model':'invalid'},422)
request('unexpected_field',{'text':'hi','history':[]},422)
for threshold in [.269,.844]:
    assert accepted(threshold,threshold) and not accepted(threshold-1e-9,threshold)
result,error=chat('http://127.0.0.1:1','Hello','distilbert');assert result is None and 'API unavailable' in error
records.append(dict(case='unavailable_api',error=error))
# Real missing-files loader test in isolated root; no production files changed.
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);p=root/'source_code/stage3_results';p.mkdir(parents=True)
    shutil.copy2(ROOT/'source_code/stage3_results/oos_thresholds.json',p/'oos_thresholds.json')
    missing=ModelStore(root);assert not missing.models and len(missing.errors)==2
    records.append(dict(case='missing_models',errors=missing.errors))
(OUT/'api_test_results.json').write_text(json.dumps(records,indent=2))
ui=[]
at=AppTest.from_file(str(ROOT/'application/app.py'),default_timeout=30).run();assert not at.exception
at.chat_input[0].set_value('Hello, how are you?').run();assert not at.exception
assert at.session_state['latest']['model']=='distilbert';ui.append('DistilBERT chat via live API')
at.sidebar.selectbox[0].set_value('baseline').run();at.chat_input[0].set_value('Hi there').run();assert at.session_state['latest']['model']=='baseline';ui.append('Baseline switching')
at.sidebar.button[0].click().run();assert at.session_state['messages']==[];ui.append('Clear history')
at.sidebar.text_input[0].set_value('http://127.0.0.1:1').run();at.chat_input[0].set_value('Hello').run();assert 'API unavailable' in at.session_state['messages'][-1]['content'];ui.append('API outage shown without fabricated prediction')
for page in ['Dataset Explorer','Model Evaluation']:
    at.sidebar.radio[0].set_value(page).run();assert not at.exception;ui.append(page+' rendered')
(OUT/'ui_test_results.json').write_text(json.dumps(ui,indent=2))
old=json.loads((OUT/'prior_hashes.json').read_text());assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in old.items())
(OUT/'integrity.json').write_text(json.dumps({'unchanged_files':len(old),'changed_files':[]},indent=2))
print('All tests passed:',len(records),'HTTP/negative cases;',len(ui),'UI flows')
