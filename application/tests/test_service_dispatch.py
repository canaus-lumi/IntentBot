"""Service dispatch regressions. Classifier cases use saved weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from application.main import app
from application.service_dispatch import REGISTRY, calculator, current_time
from test_oos_gate import provider


class DispatcherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)
        cls.client.__enter__()
        app.state.llm.key="test-only"

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)

    def send(self,text,session=None,mode="distilbert"):
        response=self.client.post("/chat",json={"text":text,"model":mode,"session_id":session})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_registry_matches_training_labels(self):
        labels=json.loads(Path("source_code/data/processed/label2id.json").read_text())
        self.assertEqual(set(REGISTRY),set(labels))
        self.assertEqual(len(REGISTRY),150)
        self.assertTrue(all(len(v["examples"])==3 for v in REGISTRY.values()))

    def test_tool_validation(self):
        self.assertEqual(calculator("Calculate 7 × (3 + 2).")[0],"35")
        for text in ("Calculate 1/0", "Calculate 2**5", "Calculate __import__('os')"):
            with self.assertRaises(ValueError):
                calculator(text)
        self.assertEqual(current_time("What time is it in Europe/London?")[1]["Time zone"],"Europe/London")
        with self.assertRaises(ValueError):
            current_time("What time is it in Springfield?")

    @patch("application.llm_client.requests.post")
    def test_real_classification_non_llm_routes(self,outbound):
        for text,intent,kind in [
            ("What is 7 x 7?","calculator","local_tool"),
            ("What time is it in London?","time","local_tool"),
            ("What is my checking account balance at Chase?","balance","service_card"),
            ("Book a flight to Tokyo.","book_flight","service_card"),
        ]:
            with self.subTest(intent=intent):
                result=self.send(text)
                self.assertTrue(result["accepted"])
                self.assertEqual((result["predicted_intent"],result["response_type"]),(intent,kind))
                self.assertEqual((result["api_calls"],result["total_tokens"]),(0,0))
        outbound.assert_not_called()

    @patch("application.llm_client.requests.post")
    def test_shopping_mutation_and_isolation(self,outbound):
        first,second=str(uuid4()),str(uuid4())
        with tempfile.TemporaryDirectory() as temp, patch("application.service_dispatch.DB",Path(temp)/"test.sqlite"):
            add=self.send("Add milk to my shopping list.",first)
            self.assertEqual(add["tool_result"]["Items"],["milk"])
            self.assertEqual(self.send("What is on my shopping list?",first)["tool_result"]["Items"],["milk"])
            self.assertEqual(self.send("What is on my shopping list?",second)["tool_result"]["Items"],[])
            self.assertEqual(self.send("Remove milk from my shopping list.",first)["tool_result"]["Items"],[])
        outbound.assert_not_called()

    @patch("application.llm_client.requests.post")
    def test_pure_llm_card_and_oos_discard_provider_reply(self,outbound):
        for intent in ("book_flight","oos"):
            outbound.return_value=provider(json.dumps({"intent":intent,"reply":"FAKE EXECUTION RESULT"}))
            result=self.send("Book a flight to Tokyo.",mode="pure_llm")
            self.assertNotIn("FAKE EXECUTION RESULT",result["reply"])
            self.assertEqual(result["response_type"],"service_card" if intent=="book_flight" else "rejection")
            self.assertEqual(result["api_calls"],1)
        self.assertEqual(outbound.call_count,2)


if __name__=="__main__":
    unittest.main()
