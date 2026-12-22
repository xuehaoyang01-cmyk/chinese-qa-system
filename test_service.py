import unittest

from service import QA

DOCS = ["北京北京北京", "北京气温3.5度", "上海天气"]


class ServiceTests(unittest.TestCase):
    def test_search(self):
        qa = QA(DOCS)
        self.assertEqual(qa.status(), {"passages": 3, "model": False})
        self.assertEqual(len(qa.ask("北京", 1)["matches"]), 1)
        self.assertIsNone(qa.ask("北京")["answer"])
        self.assertEqual(qa.ask("zzz")["matches"], [])

    def test_grounding(self):
        qa = QA(DOCS, lambda q, ctx: "3.5度")
        self.assertIsNone(qa.ask("北京", 1)["answer"])
        result = qa.ask("北京")
        self.assertEqual((result["answer"], result["source"]), ("3.5度", 2))
        self.assertIsNone(qa.ask("上海")["source"])


class APITests(unittest.TestCase):
    def test_api(self):
        from fastapi.testclient import TestClient
        from app import create_app

        with TestClient(create_app(lambda: QA(DOCS))) as client:
            self.assertIn("问简", client.get("/").text)
            self.assertEqual(client.get("/api/status").json()["passages"], 3)
            result = client.post("/api/ask", json={"question": " 北京 ", "top_k": 1})
            self.assertEqual(result.json()["question"], "北京")
            self.assertEqual(len(result.json()["matches"]), 1)
            for q, k in [(" ", 1), ("a" * 201, 1), ("北京", 6), ("北京", 0)]:
                response = client.post("/api/ask", json={"question": q, "top_k": k})
                self.assertEqual(response.status_code, 422)
