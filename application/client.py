"""HTTP only: the UI never loads or substitutes a model."""
import time
import requests

def chat(base_url, text, model):
    start=time.perf_counter()
    try:
        response=requests.post(base_url.rstrip('/')+'/chat',json={'text':text,'model':model},timeout=(3,110))
        if response.status_code != 200:
            return None, f'API request failed (HTTP {response.status_code}). Check the input or model availability.'
        result=response.json()
        result['api_roundtrip_ms']=(time.perf_counter()-start)*1000
        return result,None
    except (requests.RequestException,ValueError):
        return None,'API unavailable. Start FastAPI, check the API URL, then try again.'
