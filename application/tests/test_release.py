"""Exercise local models and isolated credentials without paid traffic."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from application.connections import headers
from application.main import app
from application.chat_ui import EXAMPLES, DOMAIN_PROMPTS, DOMAIN
from application.service_dispatch import REGISTRY
from test_oos_gate import provider


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        app.state.llm.key = None

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    @patch("application.llm_client.requests.post")
    def test_session_isolation(self, outbound):
        creds = headers("DeepSeek", "", "demo-chat", "isolated-key")
        outbound.return_value = provider("OK")
        check = self.client.post("/llm/check", headers=creds)
        self.assertEqual(check.json(), {"error": None})
        self.assertEqual(outbound.call_args.args[0], "https://api.deepseek.com/chat/completions")
        self.assertEqual(outbound.call_args.kwargs["headers"]["Authorization"], "Bearer isolated-key")
        self.assertEqual(outbound.call_args.kwargs["json"]["thinking"], {"type": "disabled"})
        self.assertNotIn("isolated-key", check.text)
        self.assertFalse(self.client.get("/health").json()["llm_configured"])
        payload = {"text": "Tell me a joke."}
        self.assertEqual(self.client.post("/chat", json=payload, headers=creds).json()["reply"], "OK")
        self.assertEqual(self.client.post("/chat", json=payload).json()["response_source"], "template")
        self.assertEqual(outbound.call_count, 2)
        outbound.return_value = provider('{"intent":"tell_joke","reply":"A short joke."}')
        response = self.client.post("/chat", json={**payload, "model":"pure_llm"}, headers=creds)
        self.assertEqual(response.json()["reply"], "A short joke.")

    @patch("application.llm_client.requests.post")
    def test_invalid_provider(self, outbound):
        creds = headers("DeepSeek", "", "demo-chat", "isolated-key")
        creds["X-IntentBot-Provider"] = "unknown"
        self.assertEqual(self.client.post("/llm/check", headers=creds).status_code, 400)
        with self.assertRaises(ValueError):
            headers("Qwen · Singapore", "invalid/path", "demo", "isolated-key")
        outbound.assert_not_called()

    def test_quick_prompts(self):
        kinds = {"Local tools":"local_tool", "Shopping list":"local_tool",
                 "Language":"llm", "Service cards":"service_card"}
        expected = {text: label for domain, items in DOMAIN_PROMPTS.items() for label, text in items.items()
                    if DOMAIN[label] == domain}
        self.assertGreaterEqual(len(set(expected.values())), 50)
        for group, (_, examples) in EXAMPLES.items():
            for text in examples:
                for mode in ("distilbert", "adaptive"):
                    with self.subTest(text=text, mode=mode):
                        result = self.client.post("/predict", json={"text":text,"model":mode}).json()
                        self.assertEqual(result["accepted"], group != "Rejection")
                        if text in expected:
                            self.assertEqual(result["predicted_intent"], expected[text])
                        elif result["accepted"]:
                            self.assertEqual(REGISTRY[result["predicted_intent"]]["response_type"], kinds[group])

    @patch("application.llm_client.requests.post")
    def test_open_chat_and_scored_mode(self, outbound):
        creds = headers("Qwen · Beijing", "trial", "qwen-plus", "fake-test-key")
        body = {"model":"pure_llm", "text":"Explain quantum entanglement."}
        for label in ("oos", "book_flight"):
            outbound.return_value = provider('{"intent":"' + label + '","reply":"Generated answer"}')
            r = self.client.post("/chat", json={**body, "free_chat":True}, headers=creds).json()
            self.assertEqual((r["accepted"], r["predicted_intent"], r["reply"]), (True, label, "Generated answer"))
            self.assertNotIn("service_card", r)
        outbound.return_value = provider('{"intent":"oos","reply":"Generated answer"}')
        self.assertFalse(self.client.post("/chat", json=body, headers=creds).json()["accepted"])
        outbound.return_value = provider('{"intent":"oos"}')
        self.assertFalse(self.client.post("/predict", json={**body, "free_chat":True}, headers=creds).json()["accepted"])
