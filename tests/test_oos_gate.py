"""Regression checks using the real saved classifiers and a controlled LLM transport."""
import json
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import requests

from application.chat_ui import accepted_history, markup
from application.inference import REJECTION
from application.main import app
from application.routing import LABELS

LOW = "Explain quantum entanglement."
HIGH = "Tell me a joke."


def provider(content, stream=False):
    reply = Mock()
    reply.status_code = 200
    reply.headers = {"Content-Type": "text/event-stream" if stream else "application/json"}
    reply.__enter__ = Mock(return_value=reply)
    reply.__exit__ = Mock(return_value=False)
    usage = {"prompt_tokens": 13, "completion_tokens": 4, "total_tokens": 17}
    reply.json.return_value = {"choices":[{"message":{"content":content}}], "usage":usage}
    if stream:
        reply.iter_lines.return_value = [
            "data: "+json.dumps({"choices":[{"delta":{"content":content},"finish_reason":"stop"}]}),
            "data: "+json.dumps({"usage":usage}),
            "data: [DONE]",
        ]
    return reply


class OOSGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        app.state.llm.key = "test-only"
        cls.store = app.state.store
        if cls.store is None or set(cls.store.models) != {"baseline","distilbert"}:
            cls.client.__exit__(None,None,None)
            raise RuntimeError("Regression tests require both saved classifier bundles.")

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def request(self, endpoint, text, model):
        response = self.client.post(endpoint,json={"text":text,"model":model})
        self.assertEqual(response.status_code,200)
        if endpoint.endswith("/stream"):
            events = [json.loads(line) for line in response.text.splitlines()]
            return events[-1]["result"],events
        return response.json(),[]

    @patch("application.llm_client.requests.post")
    def test_local_rejection_never_calls_transport(self, outbound):
        for mode in ("distilbert","baseline","adaptive"):
            for path in ("/predict","/chat","/chat/stream"):
                with self.subTest(mode=mode,path=path):
                    result, events = self.request(path,LOW,mode)
                    self.assertFalse(result["accepted"])
                    self.assertEqual(result["reply"],REJECTION)
                    self.assertEqual((result["api_calls"],result["total_tokens"]),(0,0))
                    self.assertEqual((result["input_tokens"],result["output_tokens"]),(0,0))
                    self.assertIsNone(result["generation_ms"])
                    self.assertIsNone(result["llm_first_token_ms"])
                    self.assertLess(result["confidence"],result["threshold"])
                    self.assertEqual(len(result["top3"]),3)
                    self.assertFalse(any("delta" in item for item in events))
                    if mode=="adaptive":
                        self.assertEqual(result["routing_path"],["baseline","distilbert"])
                    if mode=="distilbert":
                        self.assertEqual(result["predicted_intent"],"definition")
                        self.assertEqual(result["threshold"],0.844)
                    if mode=="baseline":
                        self.assertEqual(result["threshold"],0.269)
                    html=markup({"role":"assistant","content":result["reply"],"result":result})
                    self.assertIn('class="ib-pill">Rejected</span>',html)
                    self.assertIn("Rejected candidate",html)
        outbound.assert_not_called()

    @patch("application.llm_client.requests.post")
    def test_accepted_stream_calls_once_and_reports_latency(self, outbound):
        outbound.return_value = provider("Contact your card issuer.",stream=True)
        result,events=self.request("/chat/stream",HIGH,"distilbert")
        outbound.assert_called_once()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["predicted_intent"],"tell_joke")
        self.assertEqual(result["total_tokens"],17)
        self.assertTrue(any("delta" in item for item in events))
        self.assertGreaterEqual(result["generation_ms"],result["llm_first_token_ms"])
        self.assertGreaterEqual(result["end_to_end_ms"],result["generation_ms"])
        prompt=outbound.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertNotIn("Labels:",prompt)

    @patch("application.llm_client.requests.post")
    def test_adaptive_direct_and_predict_without_generation(self,outbound):
        result,_=self.request("/predict","Hello, how are you?","adaptive")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["routing_path"],["baseline"])
        self.assertEqual(result["threshold"],.773)
        outbound.assert_not_called()

    @patch("application.llm_client.requests.post")
    def test_pure_llm_oos_discards_reply(self,outbound):
        outbound.return_value=provider('{"intent":"oos","reply":"UNSAFE-OUT-OF-SCOPE-MARKER"}')
        result,events=self.request("/chat/stream",LOW,"pure_llm")
        outbound.assert_called_once()
        self.assertEqual(result["predicted_intent"],"oos")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reply"],REJECTION)
        self.assertNotIn("UNSAFE-OUT-OF-SCOPE-MARKER",json.dumps(events))
        self.assertEqual((result["api_calls"],result["total_tokens"]),(1,17))
        prompt=outbound.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual(set(prompt.split("Labels: ",1)[1].split(". ",1)[0].split(", ")),LABELS)

    @patch("application.llm_client.requests.post")
    def test_pure_llm_rejects_invalid_label(self,outbound):
        outbound.return_value=provider('{"intent":"invented","reply":"IGNORE"}')
        result,_=self.request("/chat",LOW,"pure_llm")
        outbound.assert_called_once()
        self.assertFalse(result["prediction_available"])
        self.assertEqual(result["status"],"Error")

    @patch("application.llm_client.requests.post",side_effect=requests.Timeout)
    def test_api_failure_uses_template_without_retry(self,outbound):
        result,_=self.request("/chat",HIGH,"distilbert")
        outbound.assert_called_once()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["response_source"],"template")
        self.assertEqual(result["reply"],self.store.responses["tell_joke"])
        self.assertIsNotNone(result["api_error"])
        self.assertEqual((result["api_calls"],result["api_failures"]),(1,1))
        self.assertIsNone(result["total_tokens"])

    def test_context_skips_entire_rejected_exchange(self):
        history=[
            {"role":"user","content":"Discard this"},
            {"role":"assistant","content":REJECTION,"result":{"accepted":False}},
            {"role":"user","content":"Keep this"},
            {"role":"assistant","content":"Hello","result":{"accepted":True}},
        ]
        self.assertEqual([m["content"] for m in accepted_history(history)],["Keep this","Hello"])


if __name__=="__main__":
    unittest.main()
