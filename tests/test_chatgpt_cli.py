"""Run the real Iter loop, its worker processes and the SDK without external requests."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]


def run_with_fake_server():
    # This runs in a separate Python process so Ctrl+C and sys.exit reach the real loop.
    def handle(transport, request):
        body = json.loads(request.content)
        assert request.headers["Authorization"] in {"Bearer test-api-key", "Bearer test-access-token"}
        with open("requests.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"url": str(request.url), "key": request.headers["Authorization"],
                                "body": body}) + "\n")
        second = Path("executed").exists()
        if request.url.path.endswith("/chat/completions"):
            if second:
                raise KeyboardInterrupt
            call = {"id": "c1", "type": "function", "function": {"name": "record", "arguments": "{}"}}
            return httpx.Response(200, json={"id": "resp", "model": "demo", "object": "chat.completion",
                                             "choices": [{"message": {"role": "assistant", "tool_calls": [call]},
                                                          "index": 0, "finish_reason": "tool_calls"}]})
        if second:
            return httpx.Response(429, json={"error": {"code": "subscription_sharing_usage_limit_exceeded"}})
        response = {"id": "resp", "status": "completed", "model": "demo",
                    "output": [{"type": "function_call", "namespace": "iter", "name": "record",
                                "arguments": "{}", "call_id": "c1"}],
                    "usage": {"input_tokens": 17, "output_tokens": 9, "input_tokens_details": {"cached_tokens": 7}}}
        event = {"type": "response.completed", "response": response}
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              content=f"data: {json.dumps(event)}\n\n")

    sys.argv = [str(ROOT / "iter.py")]
    sys.path.insert(0, str(ROOT))
    with patch.object(httpx.HTTPTransport, "handle_request", handle):
        runpy.run_path(sys.argv[0], run_name="__main__")


class IterCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.home = self.root / "profiles"
        self.env = dict(PATH=os.environ["PATH"], HOME=temp.name, ITER_CHATGPT_HOME=str(self.home),
                        LLM_MODEL="demo", REASONING_EFFORT="high", ITER_TUI="0", INIT_WAIT="0",
                        SLOW_STEP_DELAY="0", BASE_URL="https://example.invalid/v1", AI_API_KEY="test-api-key",
                        PYTHONDONTWRITEBYTECODE="1")

    def run_cli(self, *args, provider=None, mock=False):
        env = self.env.copy()
        if provider:
            env["LLM_PROVIDER"] = provider
        command = [__file__, "--mock-iter"] if mock else [str(ROOT / "iter.py"), *args]
        result = subprocess.run([sys.executable, *command],
                                env=env, cwd=self.workspace, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=20)
        self.assertNotIn("test-access-token", result.stdout + result.stderr)
        self.assertNotIn("test-refresh-token", result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def setup_loop(self):
        shutil.copyfile(ROOT / "prompt.txt", self.workspace / "prompt.txt")
        (self.workspace / "channels").mkdir()
        (self.workspace / "channels" / "test.py").write_text(
            'def receive(experience):\n    return None if experience else "Please record one step"\n')
        (self.workspace / "tools").mkdir()
        (self.workspace / "tools" / "record.py").write_text(
            'from pathlib import Path\nDESCRIPTION = "Record a step"\n'
            'def run():\n    Path("executed").write_text("done")\n    return "recorded"\n')

    def requests(self):
        history = (self.workspace / "experience.json").read_text()
        self.assertNotIn("test-access-token", history)
        self.assertNotIn("test-refresh-token", history)
        self.assertIn("Please record one step", json.loads(history)[0]["content"])
        self.assertIn("recorded", json.loads(history)[-1]["content"])
        return [json.loads(line) for line in (self.workspace / "requests.jsonl").read_text().splitlines()]

    def test_signed_out_commands_and_no_api_fallback(self):
        self.assertIn("Signed out", self.run_cli("status").stdout)
        self.assertIn("Signed out", self.run_cli("logout").stdout)
        result = self.run_cli(provider="chatgpt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("iter.py login", result.stderr)
        self.assertFalse((self.workspace / "experience.json").exists())

    def test_rejects_provider_typo_and_missing_model(self):
        self.assertIn("LLM_PROVIDER", self.run_cli(provider="chatgtp").stderr)
        del self.env["LLM_MODEL"]
        self.assertIn("LLM_MODEL", self.run_cli(provider="chatgpt").stderr)

    def test_chatgpt_plan_loop(self):
        self.home.mkdir()
        session = {"access_token": "test-access-token", "refresh_token": "test-refresh-token",
                   "expires_at": time.time()+3600, "scope": "chatgpt.tokens.use.direct"}
        (self.home / "default.json").write_text(json.dumps({"client_id": "issued", "session": session}))
        self.assertIn("Plan access granted", self.run_cli("status").stdout)
        self.setup_loop()
        result = self.run_cli(provider="chatgpt", mock=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("settings/usage", result.stderr)
        self.assertIn("7 cached input", result.stdout)
        first, second = self.requests()
        self.assertEqual(first["url"], "https://api.openai.com/v1/responses")
        self.assertEqual(first["key"], "Bearer test-access-token")
        self.assertEqual(first["body"]["tools"][0]["tools"][0]["name"], "record")
        self.assertEqual(first["body"]["reasoning"], {"effort": "high"})
        self.assertEqual(second["body"]["input"][-2]["type"], "function_call_output")
        self.assertEqual(second["body"]["input"][-2]["call_id"], "c1")

    def test_default_api_key_loop(self):
        self.setup_loop()
        result = self.run_cli(mock=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        first, second = self.requests()
        self.assertEqual(first["url"], "https://example.invalid/v1/chat/completions")
        self.assertEqual(first["key"], "Bearer test-api-key")
        self.assertEqual(first["body"]["max_tokens"], 5000)
        self.assertTrue(first["body"]["enable_thinking"])
        self.assertEqual(second["body"]["messages"][-2]["tool_call_id"], "c1")
        self.assertFalse(self.home.exists())


if __name__ == "__main__":
    if sys.argv[1:] == ["--mock-iter"]:
        run_with_fake_server()
    else:
        unittest.main()
