"""Streamlit frontend; launch from the project root."""
from pathlib import Path
import sys, os, json
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from application.client import chat
st.set_page_config(page_title='IntentBot',page_icon='💬',layout='wide')
st.markdown('''<style>.stApp {background:#f7f9fc;} h1,h2,h3 {color:#15345c;}
section[data-testid="stSidebar"] {background:#edf2f8;} .block-container {max-width:1250px;padding-top:2rem;}
div[data-testid="stChatMessage"] {background:white;border:1px solid #e1e7ef;border-radius:12px;}
.stButton>button {border-radius:8px;color:#15345c;} </style>''',unsafe_allow_html=True)
@st.cache_data
def read_json(path):return json.loads((ROOT/path).read_text())
@st.cache_data
def read_csv(path):return pd.read_csv(ROOT/path,keep_default_na=False)
def image(path,caption):
    p=ROOT/path
    if p.exists():st.image(str(p),caption=caption,width='stretch')
    else:st.warning('Saved figure unavailable: '+path)
def details(result):
    (st.success if result['accepted'] else st.warning)(result['status'])
    st.write('**Predicted intent:** '+result['predicted_intent'])
    st.caption('Best known-class candidate; rejected requests are not assigned a new trained OOS class.')
    a,b=st.columns(2);a.metric('Confidence',f"{result['confidence']:.3f}");b.metric('Fixed threshold',f"{result['threshold']:.3f}")
    st.dataframe(pd.DataFrame(result['top3']),hide_index=True,width='stretch',column_config={'probability':st.column_config.ProgressColumn('Probability',min_value=0,max_value=1,format='%.4f')})
    st.caption(f"{result['model']} · CPU · inference {result['inference_ms']:.2f} ms · API round trip {result.get('api_roundtrip_ms',0):.2f} ms")
    if result['truncated']:st.warning('Input exceeded 64 tokens. DistilBERT used only the first 64 tokens, including special tokens.')
st.sidebar.title('IntentBot')
st.sidebar.caption('A reliable intent-based chatbot\nCUHK · Data Science in Practice')
page=st.sidebar.radio('Workspace',['Chatbot','Dataset Explorer','Model Evaluation'])
st.sidebar.divider();st.sidebar.caption('150 intents · Two trained models\nFixed validation-selected thresholds')
if page=='Chatbot':
    st.title('IntentBot');st.write('Understand the request. Show the evidence.')
    st.caption('Single-turn English intent recognition. Chat history is display-only. No external actions are performed.')
    model=st.sidebar.selectbox('Model',['distilbert','baseline'],format_func=lambda x:'DistilBERT' if x=='distilbert' else 'TF-IDF + Logistic Regression')
    api=st.sidebar.text_input('API URL',value=os.environ.get('INTENTBOT_API_URL','http://127.0.0.1:8000'))
    if st.sidebar.button('Clear chat history'):
        st.session_state.messages=[]
        st.session_state.pop('latest',None)
    if 'messages' not in st.session_state:st.session_state.messages=[]
    left,right=st.columns([1.7,1],gap='large')
    with left:
        st.subheader('Conversation')
        for msg in st.session_state.messages:
            with st.chat_message(msg['role']):
                st.write(msg['content'])
                if 'result' in msg:
                    r=msg['result'];st.caption(f"{r['model']} · {r['status']} · {r['predicted_intent']} · confidence {r['confidence']:.3f}")
        if not st.session_state.messages:st.info('Try an example or enter a short request below.')
        examples=['Hello, how are you?','Set an alarm for 7 am','What time is it in phoenix','Explain quantum entanglement']
        chosen=st.selectbox('Example request',examples)
        use=st.button('Send example')
        prompt=st.chat_input('Type a request in English (up to 2000 characters)',max_chars=2000)
        text=chosen if use else prompt
        if text:
            st.session_state.messages.append({'role':'user','content':text})
            with st.spinner('Recognizing intent...'):result,error=chat(api,text,model)
            if error:
                st.session_state.messages.append({'role':'assistant','content':error});st.session_state.pop('latest',None)
            else:
                st.session_state.messages.append({'role':'assistant','content':result['reply'],'result':result});st.session_state.latest=result
            st.rerun()
    with right:
        with st.container(border=True):
            st.subheader('Latest inference')
            if 'latest' in st.session_state:details(st.session_state.latest)
            else:st.write('Send a request to inspect the prediction, confidence and rejection decision.')
            st.caption('A high confidence score can still be wrong. No generative model is used.')
elif page=='Dataset Explorer':
    st.title('Dataset Explorer');st.caption('CLINC150 · Original official splits · Saved Stage 1 artifacts')
    stats=read_csv('source_code/statistics/split_summary.csv')
    a,b,c=st.columns(3);a.metric('Known intents',150);b.metric('Known-intent samples',22500);c.metric('OOS samples',1200)
    st.dataframe(stats,hide_index=True,width='stretch')
    a,b=st.columns(2)
    with a:image('source_code/figures/01_split_sizes.png','Official train, validation and test splits')
    with b:image('source_code/figures/04_known_vs_oos.png','Known intents and out-of-scope samples')
    image('source_code/figures/03_text_length.png','Text length distribution from Stage 1')
    st.subheader('Intent catalog')
    labels=read_json('source_code/data/processed/label2id.json');st.dataframe(pd.DataFrame({'Intent':list(labels),'Label ID':list(labels.values())}),hide_index=True,width='stretch',height=260)
    st.subheader('Real dataset samples')
    split=st.selectbox('Official split',['train','val','test','oos_train','oos_val','oos_test'])
    data=read_csv(f'source_code/data/processed/{split}.csv')
    intent=st.selectbox('Intent filter',['All']+sorted(data.intent.unique().tolist()))
    if intent!='All':data=data[data.intent==intent]
    st.dataframe(data[['source_index','text','intent']].head(20),hide_index=True,width='stretch')
    st.caption('Five cross-split duplicate texts and four conflicting labels were preserved and documented.')
else:
    st.title('Model Evaluation');st.caption('Real saved results · No live training · Official test split')
    scores=read_json('source_code/stage3_results/classification_metrics.json')
    st.dataframe(pd.DataFrame(scores).T, width='stretch')
    a,b=st.columns(2)
    with a:image('source_code/figures/stage3/01_training_validation_loss.png','Three recorded training epochs')
    with b:image('source_code/figures/stage3/03_model_performance_comparison.png','Official test performance')
    image('source_code/figures/stage3/04_cpu_inference_comparison.png','Saved CPU batch benchmark')
    st.info('Batch benchmark: Apple M5 CPU, 4 threads, 4500 texts, batch 16, median of 3 runs. This differs from single-request inference and API round-trip latency displayed in Chatbot.')
    model=st.selectbox('Inspect model',['distilbert','baseline'])
    oos=read_json('source_code/stage3_results/oos_test_metrics.json')[model]
    a,b,c=st.columns(3);a.metric('OOS F1',f"{oos['oos_f1']:.2%}");b.metric('OOS recall',f"{oos['oos_recall']:.2%}");c.metric('OOS AUROC',f"{oos['auroc']:.4f}")
    image(f'source_code/figures/stage3/{model}_confusion_matrix_local.png','Selected intent submatrix; other classes omitted')
    a,b=st.columns(2)
    with a:image(f'source_code/figures/stage3/{model}_confidence_distribution.png','ID and OOS test confidence')
    with b:image(f'source_code/figures/stage3/{model}_threshold_analysis.png','Threshold selected using validation only')
    st.subheader('Limitations')
    st.write('MSP is uncalibrated. High-confidence errors and unknown requests accepted as known intents remain. Only 100 OOS validation examples and one training seed were used. Official label conflicts were retained. Accepted-ID accuracy must be interpreted together with rejection coverage.')
    st.dataframe(read_csv(f'source_code/stage3_results/{model}_high_confidence_errors.csv'),hide_index=True,width='stretch')
