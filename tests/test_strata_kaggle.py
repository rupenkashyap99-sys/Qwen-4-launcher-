import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import strata_kaggle as sk


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Strata_Kaggle_Launcher.ipynb"


class OllamaKaggleTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_preserves_original_21_cells_and_ids(self):
        self.assertEqual(len(self.notebook["cells"]), 21)
        self.assertEqual(
            [cell.get("id") for cell in self.notebook["cells"]],
            ["welcome", "config", "auth", "load", "restore", "cache", "plan",
             "launchplan", "launch", "start", "verify", "testapi", "upload",
             "savecache", "opencode", "printconfig", "monitor-title",
             "monitor-six-hours", "monitor-note", None, None],
        )

    def test_notebook_code_cells_are_valid_python(self):
        for index, cell in enumerate(self.notebook["cells"]):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", []))
                try:
                    ast.parse(source)
                except SyntaxError as exc:
                    self.fail(f"Notebook code cell {index} is invalid Python: {exc}")

    def test_notebook_uses_ollama_and_no_vllm_runtime_flow(self):
        source = "\n".join("".join(c.get("source", [])) for c in self.notebook["cells"]).lower()
        self.assertIn("qwen3.6:35b-a3b-coding", source)
        self.assertIn("65536", source)
        self.assertIn("start_ollama_server", source)
        self.assertIn("verify_ollama_gpu_allocation", source)
        self.assertNotIn("launch_vllm", source)
        self.assertNotIn("install_vllm", source)
        self.assertIn("ollama-qwen35b-64k-migration", source)

    def test_helper_module_exposes_ollama_runtime(self):
        self.assertEqual(sk.OLLAMA_PORT, 11434)
        self.assertEqual(sk.OLLAMA_CONTEXT, 65536)
        self.assertEqual(sk.OLLAMA_SOURCE_MODEL, "qwen3.6:35b-a3b-coding")
        self.assertTrue(callable(sk.start_ollama_server))
        self.assertTrue(callable(sk.ollama_openai_gateway))
        self.assertTrue(callable(sk.verify_ollama_public_endpoint))

    def test_ollama_model_store_format_is_distinct_from_hf_cache(self):
        self.assertEqual(sk.MODEL_CACHE_FORMAT, "ollama.model-store.v1")
        self.assertEqual(sk.RUNTIME_CACHE_FORMAT, "ollama.environment-cache.v1")
        source = (ROOT / "scripts" / "strata_kaggle.py").read_text(encoding="utf-8")
        self.assertIn('"manifests"', source)
        self.assertIn('"blobs"', source)
        self.assertIn("ollama-cache-manifest.json", source)

    def test_public_gateway_authenticates_and_strips_authorization(self):
        source = (ROOT / "scripts" / "strata_kaggle.py").read_text(encoding="utf-8")
        self.assertIn('secrets.compare_digest(supplied,expected)', source)
        self.assertIn('"authorization"', source)
        self.assertIn('if not path.startswith("/v1/")', source)
        self.assertIn('OLLAMA_HOST}:{ollama_port}', source)

    def test_ensure_api_key_is_private_and_uses_ollama_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "ollama.key"
            with patch.object(sk, "API_KEY_FILE", key_path), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OLLAMA_API_KEY", None)
                key = sk.ensure_api_key(None)
                self.assertEqual(os.environ["OLLAMA_API_KEY"], key)
                self.assertEqual(key_path.read_text(encoding="utf-8").strip(), key)
                self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)

    def test_opencode_config_uses_ollama_provider_and_64k(self):
        value = json.loads(sk.ollama_opencode_config_snippet(
            "https://sample.trycloudflare.com", "qwen3.6-35b-coding-64k"))
        provider = value["providers"]["ollama-kaggle"]
        self.assertEqual(value["model"], "ollama-kaggle/qwen3.6-35b-coding-64k")
        self.assertEqual(provider["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(provider["settings"]["baseURL"], "https://sample.trycloudflare.com/v1")
        self.assertEqual(provider["settings"]["apiKey"], "{env:OLLAMA_API_KEY}")
        model = provider["models"]["qwen3.6-35b-coding-64k"]
        self.assertEqual(model["limit"]["context"], 65536)
        self.assertTrue(model["capabilities"]["tools"])

    def test_dashboard_tps_uses_actual_ollama_duration_fields(self):
        response = MagicMock()
        response.json.return_value = {
            "message": {"content": "hello"},
            "eval_count": 120,
            "eval_duration": 4_000_000_000,
            "prompt_eval_count": 80,
            "prompt_eval_duration": 2_000_000_000,
        }
        response.raise_for_status.return_value = None
        with patch("requests.post", return_value=response):
            answer = sk.ollama_dashboard_chat("test", history=[])
        self.assertEqual(answer, "hello")
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["output_tokens"], 120)
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["output_tokens_per_second"], 30.0)
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["input_tokens_per_second"], 40.0)

    def test_ollama_gateway_is_not_bound_to_public_interface(self):
        source = (ROOT / "scripts" / "strata_kaggle.py").read_text(encoding="utf-8")
        self.assertIn('ThreadingHTTPServer(("127.0.0.1",int(gateway_port))', source)
        self.assertIn('f"http://{OLLAMA_HOST}:{ollama_port}{self.path}"', source)
        self.assertIn('"--protocol","http2"', source)
        self.assertIn('"--edge-ip-version","4"', source)

    def test_no_vllm_dependency_remains(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        self.assertNotIn("vllm", requirements)
        self.assertNotIn("huggingface_hub", requirements)
        self.assertNotIn("vllm", project)
        self.assertNotIn("huggingface_hub", project)


if __name__ == "__main__":
    unittest.main()
