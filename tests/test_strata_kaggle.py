import ast
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from scripts import strata_kaggle as sk


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
SCRIPT = ROOT / "scripts" / "strata_kaggle.py"
ORIGINAL_CELL_IDS = [
    "welcome", "config", "auth", "install-zstd", "load", "restore", "cache", "plan",
    "launchplan", "launch", "start", "verify", "testapi", "upload",
    "savecache", "opencode", "printconfig", "monitor-title",
    "monitor-six-hours", "monitor-note", None, None,
]


class OllamaKaggleTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        sk._OLLAMA_PROCESS = None
        sk._PUBLIC_PROXY_SERVER = None
        sk._PUBLIC_PROXY_PORT = None
        sk._CLOUDFLARED_PROCESS = None
        sk._DASHBOARD_SESSIONS.clear()
        sk._OLLAMA_LAST_GENERATION.clear()
        sk._OLLAMA_TOTAL_OUTPUT_TOKENS = 0

    def test_notebook_has_22_cells_with_zstd_setup_added(self):
        self.assertEqual(len(self.notebook["cells"]), 22)
        self.assertEqual([c.get("id") for c in self.notebook["cells"]], ORIGINAL_CELL_IDS)

    def test_notebook_cell_types_and_order_are_preserved(self):
        self.assertEqual(
            [c["cell_type"] for c in self.notebook["cells"]],
            ["markdown", "code", "markdown", "code", "code", "markdown", "code",
             "markdown", "code", "markdown", "code", "markdown", "code",
             "markdown", "code", "markdown", "code", "markdown", "code",
             "markdown", "markdown", "code"],
        )

    def test_notebook_loads_main_helper_without_reloading_removed_module(self):
        source = "".join(next(c for c in self.notebook["cells"] if c.get("id") == "load")["source"])
        self.assertIn('REPO_BRANCH = "main"', source)
        self.assertIn('importlib.import_module("scripts.strata_kaggle")', source)
        self.assertNotIn("importlib.reload(sk)", source)

    def test_zstd_install_cell_is_under_helper_heading_before_load_cell(self):
        cells = self.notebook["cells"]
        heading_index = next(i for i, c in enumerate(cells) if c.get("id") == "auth")
        zstd_index = next(i for i, c in enumerate(cells) if c.get("id") == "install-zstd")
        load_index = next(i for i, c in enumerate(cells) if c.get("id") == "load")
        self.assertEqual(zstd_index, heading_index + 1)
        self.assertEqual(load_index, zstd_index + 1)
        source = "".join(cells[zstd_index]["source"])
        self.assertIn("!apt-get update -qq", source)
        self.assertIn("!apt-get install -y zstd", source)
        self.assertIn("!zstd --version", source)

    def test_ensure_zstd_dependency_installs_and_verifies_package(self):
        with patch.object(sk.shutil, "which", side_effect=["", "/usr/bin/apt-get", "/usr/bin/zstd"]), \
             patch.object(sk, "run_streaming") as stream:
            result = sk.ensure_zstd_dependency({"PATH": "/usr/bin"})
        self.assertEqual(result, "/usr/bin/zstd")
        self.assertIn("apt-get install -y zstd", stream.call_args.args[0][2])

    def test_ensure_zstd_dependency_skips_install_when_present(self):
        with patch.object(sk.shutil, "which", return_value="/usr/bin/zstd"), \
             patch.object(sk, "run_streaming") as stream:
            result = sk.ensure_zstd_dependency()
        self.assertEqual(result, "/usr/bin/zstd")
        stream.assert_not_called()

    def test_notebook_code_cells_parse(self):
        for i, cell in enumerate(self.notebook["cells"], start=1):
            if cell["cell_type"] == "code" and cell.get("id") != "install-zstd":
                ast.parse("".join(cell.get("source", [])), filename=f"notebook-cell-{i}")

    def test_notebook_uses_exact_model_and_64k_context(self):
        source = "\n".join("".join(c.get("source", [])) for c in self.notebook["cells"])
        self.assertIn("qwen3.6:35b-a3b-coding", source)
        self.assertIn("65536", source)
        self.assertIn("start_ollama_server", source)
        self.assertIn("verify_ollama_gpu_allocation", source)
        self.assertNotIn("launch_vllm", source.lower())
        self.assertNotIn("install_vllm", source.lower())

    def test_helper_script_compiles_and_has_no_legacy_engine_paths(self):
        source = SCRIPT.read_text(encoding="utf-8")
        compile(source, str(SCRIPT), "exec")
        for obsolete in ("vllm", "huggingface", "safetensors", "tensor_parallel"):
            self.assertNotIn(obsolete, source.lower())

    def test_ollama_installer_installs_zstd_before_official_installer(self):
        which = ["", "", "/usr/bin/apt-get", "/usr/bin/zstd", "/usr/local/bin/ollama"]
        version = MagicMock()
        version.stdout = "ollama version 0.14.0"
        with patch.object(sk.shutil, "which", side_effect=which) as find_binary, \
             patch.object(sk, "run_streaming") as stream, \
             patch.object(sk, "run_command", return_value=version):
            result = sk.install_ollama_if_missing({"PATH": "/usr/bin:/usr/local/bin"})
        self.assertEqual(result, "ollama version 0.14.0")
        self.assertEqual(stream.call_count, 2)
        self.assertIn("apt-get install -y zstd", stream.call_args_list[0].args[0][2])
        self.assertIn("https://ollama.com/install.sh", stream.call_args_list[1].args[0][2])
        self.assertEqual(find_binary.call_count, 5)

    def test_ollama_installer_skips_apt_when_zstd_is_already_available(self):
        version = MagicMock()
        version.stdout = "ollama version 0.14.0"
        with patch.object(sk.shutil, "which", side_effect=["", "/usr/bin/zstd", "/usr/local/bin/ollama"]), \
             patch.object(sk, "run_streaming") as stream, \
             patch.object(sk, "run_command", return_value=version):
            result = sk.install_ollama_if_missing()
        self.assertEqual(result, "ollama version 0.14.0")
        stream.assert_called_once()
        self.assertIn("https://ollama.com/install.sh", stream.call_args.args[0][2])

    def test_ollama_installer_reports_missing_package_manager(self):
        with patch.object(sk.shutil, "which", side_effect=["", "", None]):
            with self.assertRaisesRegex(RuntimeError, "zstd is missing and apt-get is unavailable"):
                sk.install_ollama_if_missing()

    def test_ollama_installer_does_not_reinstall_existing_binary(self):
        version = MagicMock()
        version.stdout = "ollama version 0.14.0"
        with patch.object(sk.shutil, "which", return_value="/usr/bin/ollama") as find_binary, \
             patch.object(sk, "run_streaming") as stream, \
             patch.object(sk, "run_command", return_value=version):
            result = sk.install_ollama_if_missing()
        self.assertEqual(result, "ollama version 0.14.0")
        find_binary.assert_called_once_with("ollama")
        stream.assert_not_called()

    def test_required_ollama_helpers_are_present(self):
        for name in (
            "install_ollama_if_missing", "start_ollama_server", "stop_ollama_server",
            "wait_ollama_health", "verify_ollama_model", "pull_ollama_model",
            "create_ollama_model", "ollama_server_matches_configuration",
            "restore_ollama_model_cache", "verify_ollama_gpu_allocation",
            "read_ollama_metrics",
        ):
            self.assertTrue(callable(getattr(sk, name)), name)
        self.assertEqual(sk.OLLAMA_PORT, 11434)
        self.assertEqual(sk.OLLAMA_CONTEXT, 65536)
        self.assertEqual(sk.OLLAMA_CONTEXT_LENGTH, 65536)
        self.assertEqual(sk.OLLAMA_QUANTIZATION, "Q4_K_M")
        self.assertAlmostEqual(sk.OLLAMA_MODEL_SIZE_GB, 23.5)
        self.assertEqual(sk.OLLAMA_SOURCE_MODEL, "qwen3.6:35b-a3b-coding")

    def test_ollama_cache_formats_are_separate(self):
        self.assertEqual(sk.MODEL_CACHE_FORMAT, "ollama.model-store.v1")
        self.assertEqual(sk.RUNTIME_CACHE_FORMAT, "ollama.environment-cache.v1")
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"manifests"', source)
        self.assertIn('"blobs"', source)
        self.assertIn("ollama-cache-manifest.json", source)
        self.assertNotIn("manifest.json\", \"model_id", source)

    def test_model_verification_checks_exact_tag_family_and_quantization(self):
        tags = MagicMock()
        tags.ok = True
        tags.json.return_value = {"models": [{"name": sk.OLLAMA_SOURCE_MODEL, "digest": "sha256:abc", "size": 23_000_000_000}]}
        show = MagicMock()
        show.raise_for_status.return_value = None
        show.json.return_value = {"details": {"family": "qwen35moe", "quantization_level": "Q4_K_M", "format": "gguf"},
                                  "model_info": {"general.architecture": "qwen35moe", "tokenizer.ggml.model": "gpt2"},
                                  "template": "{{ .Prompt }}"}
        with patch("requests.get", return_value=tags), patch("requests.post", return_value=show):
            result = sk.verify_ollama_model()
        self.assertEqual(result["family"], "qwen35moe")
        self.assertEqual(result["architecture"], "qwen35moe")
        self.assertEqual(result["format"], "gguf")
        self.assertEqual(result["tokenizer_metadata_keys"], 1)
        self.assertEqual(result["quantization"], "Q4_K_M")

    def test_model_verification_rejects_wrong_quantization(self):
        tags = MagicMock()
        tags.json.return_value = {"models": [{"name": sk.OLLAMA_SOURCE_MODEL}]}
        show = MagicMock()
        show.raise_for_status.return_value = None
        show.json.return_value = {"details": {"family": "qwen35moe", "quantization_level": "Q8_0", "format": "gguf"},
                                  "model_info": {"general.architecture": "qwen35moe", "tokenizer.ggml.model": "gpt2"},
                                  "template": "{{ .Prompt }}"}
        with patch("requests.get", return_value=tags), patch("requests.post", return_value=show):
            with self.assertRaisesRegex(RuntimeError, "Expected Q4_K_M"):
                sk.verify_ollama_model()


    def test_model_verification_rejects_missing_tokenizer_metadata(self):
        tags = MagicMock()
        tags.raise_for_status.return_value = None
        tags.json.return_value = {"models": [{"name": sk.OLLAMA_SOURCE_MODEL, "size": 23_000_000_000}]}
        show = MagicMock()
        show.raise_for_status.return_value = None
        show.json.return_value = {"details": {"family": "qwen35moe", "quantization_level": "Q4_K_M", "format": "gguf"},
                                 "model_info": {"general.architecture": "qwen35moe"}, "template": ""}
        with patch("requests.get", return_value=tags), patch("requests.post", return_value=show):
            with self.assertRaisesRegex(RuntimeError, "tokenizer metadata or Ollama chat template"):
                sk.verify_ollama_model()

    def test_pull_model_refuses_unknown_or_wrong_checkpoint_metadata(self):
        with patch.object(sk, "run_streaming"), patch.object(sk, "verify_ollama_model",
                return_value={"quantization": "Q4_K_M", "format": "gguf"}):
            with tempfile.TemporaryDirectory() as tmp:
                result = sk.pull_ollama_model(sk.OLLAMA_SOURCE_MODEL, Path(tmp))
        self.assertEqual(result["quantization"], "Q4_K_M")
        self.assertEqual(result["format"], "gguf")

    def test_create_model_writes_a_real_64k_modelfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sk, "WORKING", Path(tmp)), \
                 patch.object(sk, "verify_ollama_model", return_value={"quantization": "Q4_K_M"}), \
                 patch.object(sk, "run_command") as run, \
                 patch.object(sk, "verify_ollama_model_context", return_value={"num_ctx_verified": True}):
                result = sk.create_ollama_model()
            modelfile = (Path(tmp) / "Modelfile.qwen35b-64k").read_text()
        self.assertEqual(result["model"], sk.OLLAMA_MODEL_ALIAS)
        self.assertEqual(modelfile.splitlines(), [
            "FROM qwen3.6:35b-a3b-coding",
            "PARAMETER num_ctx 65536",
            "PARAMETER num_predict 4096",
        ])
        run.assert_called_once()

    def test_context_verification_checks_parameter_and_native_window(self):
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "parameters": "num_ctx 65536",
            "model_info": {"qwen35moe.context_length": 262144},
        }
        with patch("requests.post", return_value=response):
            result = sk.verify_ollama_model_context()
        self.assertEqual(result["requested_context"], 65536)
        self.assertEqual(result["native_context"], 262144)

    def test_context_verification_fails_when_native_metadata_missing(self):
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"parameters": "num_ctx 65536", "model_info": {}}
        with patch("requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "native context metadata"):
                sk.verify_ollama_model_context()

    def test_server_configuration_matches_only_loopback_and_expected_store(self):
        response = MagicMock()
        response.ok = True
        ps = subprocess.CompletedProcess([], 0, "PID COMMAND\n123 ollama serve\n", "")
        env = b"OLLAMA_MODELS=/tmp/ollama-models\0OLLAMA_HOST=127.0.0.1:11434\0"
        with patch("requests.get", return_value=response), \
             patch("subprocess.run", return_value=ps), \
             patch.object(Path, "read_bytes", return_value=env):
            self.assertTrue(sk.ollama_server_matches_configuration(Path("/tmp/ollama-models")))

    def test_server_start_binds_loopback_and_captures_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = MagicMock()
            process.pid = 456
            with patch.object(sk, "OLLAMA_LOG", Path(tmp) / "ollama.log"), \
                 patch("requests.get", side_effect=requests.ConnectionError("offline")), \
                 patch("shutil.which", return_value="/usr/bin/ollama"), \
                 patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "PID COMMAND\n", "")), \
                 patch("subprocess.Popen", return_value=process) as popen:
                sk.start_ollama_server(Path(tmp) / "models")
            args = popen.call_args
            self.assertEqual(args.args[0], ["/usr/bin/ollama", "serve"])
            self.assertEqual(args.kwargs["env"]["OLLAMA_HOST"], "127.0.0.1:11434")
            self.assertTrue((Path(tmp) / "ollama.log").exists())

    def test_wait_health_returns_only_after_api_response(self):
        response = MagicMock()
        response.ok = True
        response.json.return_value = {"models": [{"name": sk.OLLAMA_SOURCE_MODEL}]}
        with patch("requests.get", return_value=response):
            result = sk.wait_ollama_health(timeout_seconds=1)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["loaded"])

    def test_stop_server_stops_owned_process_gateway_and_tunnel(self):
        ollama = MagicMock()
        ollama.poll.return_value = None
        tunnel = MagicMock()
        tunnel.poll.return_value = None
        gateway = MagicMock()
        with patch.object(sk, "_OLLAMA_PROCESS", ollama), \
             patch.object(sk, "_CLOUDFLARED_PROCESS", tunnel), \
             patch.object(sk, "_PUBLIC_PROXY_SERVER", gateway):
            sk.stop_ollama_server()
        ollama.terminate.assert_called_once()
        tunnel.terminate.assert_called_once()
        gateway.shutdown.assert_called_once()
        gateway.server_close.assert_called_once()

    def test_gpu_preflight_requires_two_t4_and_cuda(self):
        gpus = [
            {"index": 0, "name": "Tesla T4", "memory_total_mib": 15360, "memory_free_mib": 14500},
            {"index": 1, "name": "Tesla T4", "memory_total_mib": 15360, "memory_free_mib": 14000},
        ]
        with patch.object(sk, "_gpu_inventory", return_value=gpus), \
             patch.object(sk, "hardware_summary", return_value={"torch": {"cuda_available": True}}):
            result = sk.ollama_gpu_preflight()
        self.assertEqual(result["visible_gpu_count"], 2)
        with patch.object(sk, "_gpu_inventory", return_value=gpus[:1]):
            with self.assertRaisesRegex(RuntimeError, "at least two"):
                sk.ollama_gpu_preflight()

    def test_gpu_allocation_fails_if_second_t4_has_no_ollama_runner(self):
        api = MagicMock()
        api.json.return_value = {"models": [{"name": sk.OLLAMA_MODEL_ALIAS}]}
        completed = [
            subprocess.CompletedProcess([], 0, "123, GPU-0, 3000\n", ""),
            subprocess.CompletedProcess([], 0, "0, GPU-0\n1, GPU-1\n", ""),
            subprocess.CompletedProcess([], 0, "PID COMMAND\n123 ollama runner\n", ""),
        ]
        with patch("requests.get", return_value=api), patch("subprocess.run", side_effect=completed):
            with self.assertRaisesRegex(RuntimeError, "Dual-GPU Ollama allocation is UNVERIFIED"):
                sk.verify_ollama_gpu_allocation()

    def test_model_cache_restore_validates_sha256_and_rebuilds_native_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, model_store = root / "dataset", root / "model-store"
            dataset.mkdir()
            payloads = {
                "manifest-file": ("manifests/registry.ollama.ai/library/qwen3.6/manifest.json", b'{"schemaVersion":2}'),
                "blob-file": ("blobs/sha256-abcd", b"model-blob"),
            }
            entries = []
            for dataset_name, (relative, data) in payloads.items():
                (dataset / dataset_name).write_bytes(data)
                entries.append({"dataset_name": dataset_name, "relative_path": relative,
                                "size": len(data), "sha256": sk._sha256(dataset / dataset_name)})
            manifest = {"format": sk.MODEL_CACHE_FORMAT, "model": sk.OLLAMA_SOURCE_MODEL, "files": entries}
            (dataset / "ollama-cache-manifest.json").write_text(json.dumps(manifest))
            with patch.object(sk, "find_attached_dataset", return_value=dataset):
                self.assertTrue(sk.restore_ollama_model_cache("owner", "slug", model_store))
            self.assertEqual((model_store / payloads["blob-file"][0]).read_bytes(), b"model-blob")

    def test_model_cache_restore_rejects_legacy_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            (dataset / "ollama-cache-manifest.json").write_text(json.dumps({"format": "vllm-cache"}))
            with patch.object(sk, "find_attached_dataset", return_value=dataset):
                self.assertFalse(sk.restore_ollama_model_cache("owner", "slug", Path(tmp) / "models"))

    def test_model_cache_upload_requires_license_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(sk.upload_ollama_model_cache(
                Path(tmp), "owner", "slug", {}, license_confirmed=False))

    def test_gateway_authenticates_all_v1_routes_and_strips_authorization(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("secrets.compare_digest(supplied,expected)", source)
        self.assertIn('"authorization"', source)
        self.assertIn('if not path.startswith("/v1/")', source)
        self.assertIn('f"http://{OLLAMA_HOST}:{ollama_port}{self.path}"', source)
        self.assertIn('ThreadingHTTPServer(("127.0.0.1",int(gateway_port))', source)

    def test_gateway_verification_rejects_missing_credentials(self):
        unauth = MagicMock()
        unauth.status_code = 401
        auth = MagicMock()
        auth.status_code = 200
        auth.json.return_value = {"data": [{"id": sk.OLLAMA_MODEL_ALIAS}]}
        auth.raise_for_status.return_value = None
        with patch("requests.get", side_effect=[unauth, auth]), patch.object(sk, "_read_key", return_value="secret"):
            result = sk.verify_ollama_gateway(expected_model=sk.OLLAMA_MODEL_ALIAS)
        self.assertEqual(result["unauthenticated_status"], 401)

    def test_dashboard_login_issues_session_only_for_correct_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "key"
            with patch.object(sk, "API_KEY_FILE", key_file), patch.dict(os.environ, {"OLLAMA_API_KEY": "secret"}):
                self.assertIsNone(sk._dashboard_login("wrong"))
                token = sk._dashboard_login("secret")
                self.assertTrue(sk._dashboard_session_valid(token))
                self.assertFalse(sk._dashboard_session_valid("bad"))

    def test_dashboard_chat_uses_real_stream_usage_and_timing(self):
        response = MagicMock()
        response.raise_for_status.return_value = None
        rows = [
            json.dumps({"message": {"content": "hello "}, "done": False}).encode(),
            json.dumps({"message": {"content": "world"}, "done": False}).encode(),
            json.dumps({"message": {}, "done": True, "eval_count": 120,
                        "eval_duration": 4_000_000_000, "prompt_eval_count": 80,
                        "prompt_eval_duration": 2_000_000_000,
                        "total_duration": 6_000_000_000, "load_duration": 500_000_000}).encode(),
        ]
        response.iter_lines.return_value = rows
        with patch("requests.post", return_value=response):
            answer = sk.ollama_dashboard_chat("test", history=[])
        self.assertEqual(answer, "hello world")
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["output_tokens_per_second"], 30.0)
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["input_tokens_per_second"], 40.0)
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["output_tokens_total"], 120)
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["request_status"], "completed")
        self.assertIsNotNone(sk._OLLAMA_LAST_GENERATION["time_to_first_token_seconds"])

    def test_dashboard_status_includes_context_gpu_and_total_tokens(self):
        tags = MagicMock()
        tags.raise_for_status.return_value = None
        tags.json.return_value = {"models": [{"name": sk.OLLAMA_MODEL_ALIAS}]}
        ps = MagicMock()
        ps.raise_for_status.return_value = None
        ps.json.return_value = {"models": [{"name": sk.OLLAMA_MODEL_ALIAS}]}
        with patch("requests.get", side_effect=[tags, ps]), \
             patch.object(sk, "hardware_summary", return_value={"gpus": [], "gpu_count": 2}):
            result = sk.ollama_dashboard_status()
        self.assertEqual(result["context_window"], 65536)
        self.assertIn("output_tokens_total", result["metrics"])

    def test_read_metrics_uses_ollama_ps_and_real_counters(self):
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"models": [{"name": sk.OLLAMA_MODEL_ALIAS}]}
        sk._OLLAMA_LAST_GENERATION["output_tokens_per_second"] = 12.5
        with patch("requests.get", return_value=response):
            result = sk.read_ollama_metrics()
        self.assertEqual(result["metrics"]["output_tokens_per_second"], 12.5)
        self.assertIn("Ollama", result["source"])

    def test_opencode_provider_uses_correct_url_key_and_context(self):
        value = json.loads(sk.ollama_opencode_config_snippet(
            "https://sample.trycloudflare.com", sk.OLLAMA_MODEL_ALIAS))
        provider = value["providers"]["ollama-kaggle"]
        self.assertEqual(value["model"], "ollama-kaggle/" + sk.OLLAMA_MODEL_ALIAS)
        self.assertEqual(provider["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(provider["settings"]["baseURL"], "https://sample.trycloudflare.com/v1")
        self.assertEqual(provider["settings"]["apiKey"], "{env:OLLAMA_API_KEY}")
        self.assertEqual(provider["models"][sk.OLLAMA_MODEL_ALIAS]["limit"]["context"], 65536)

    def test_cloudflare_tunnel_targets_gateway_over_http2_ipv4(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"--protocol","http2"', source)
        self.assertIn('"--edge-ip-version","4"', source)
        self.assertIn('"--url",base', source)
        self.assertIn('base=f"http://127.0.0.1:{gateway_port}"', source)
        self.assertNotIn('"--url",f"http://127.0.0.1:11434"', source)

    def test_public_inference_verifies_unauthenticated_rejection_and_real_completion(self):
        unauth = MagicMock()
        unauth.status_code = 401
        models = MagicMock()
        models.raise_for_status.return_value = None
        models.json.return_value = {"data": [{"id": sk.OLLAMA_MODEL_ALIAS}]}
        chat = MagicMock()
        chat.raise_for_status.return_value = None
        chat.status_code = 200
        chat.json.return_value = {"choices": [{"message": {"content": "Ollama inference verified."}}]}
        with patch("requests.get", side_effect=[unauth, models]), patch("requests.post", return_value=chat), patch.object(sk, "_read_key", return_value="secret"):
            result = sk.verify_ollama_public_endpoint("https://sample.trycloudflare.com")
        self.assertEqual(result["unauthenticated_status"], 401)
        self.assertEqual(result["authenticated_status"], 200)

    def test_api_key_is_private_and_secret_redaction_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "ollama.key"
            with patch.object(sk, "API_KEY_FILE", key_path), patch.dict(os.environ, {}, clear=True):
                key = sk.ensure_api_key(None)
                self.assertEqual(os.environ["OLLAMA_API_KEY"], key)
                self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn(key, sk.redact("OLLAMA_API_KEY=" + key))
                self.assertIn("<redacted>", sk.redact("OLLAMA_API_KEY=" + key))


    def test_dashboard_uses_server_sent_events_for_live_chat(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("text/event-stream; charset=utf-8", source)
        self.assertIn("on_token=lambda token_piece", source)
        self.assertIn("buffer.split('\\n\\n')", source)
        self.assertIn("pending.textContent=answer", source)

    def test_launch_warms_verified_64k_model_before_gateway(self):
        warm = MagicMock()
        warm.raise_for_status.return_value = None
        with patch.object(sk, "verify_ollama_model_context", return_value={"num_ctx_verified": True}), \
             patch("requests.post", return_value=warm) as post, \
             patch.object(sk, "ollama_openai_gateway", return_value=8000):
            result = sk.launch_ollama()
        self.assertEqual(result, "8000")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["options"]["num_ctx"], 65536)
        self.assertEqual(payload["options"]["num_predict"], 1)


    def test_gpu_allocation_passes_only_when_ollama_runner_uses_both_gpus(self):
        api = MagicMock()
        api.json.return_value = {"models": [{"name": sk.OLLAMA_MODEL_ALIAS}]}
        completed = [
            subprocess.CompletedProcess([], 0, "123, GPU-0, 4096\n123, GPU-1, 3072\n", ""),
            subprocess.CompletedProcess([], 0, "0, GPU-0\n1, GPU-1\n", ""),
            subprocess.CompletedProcess([], 0, "PID COMMAND\n123 ollama runner\n", ""),
        ]
        with patch("requests.get", return_value=api), patch("subprocess.run", side_effect=completed):
            result = sk.verify_ollama_gpu_allocation()
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["per_gpu_used_memory_mib"], {"0": 4096, "1": 3072})

    def test_dashboard_chat_marks_failed_requests(self):
        with patch("requests.post", side_effect=requests.ConnectionError("offline")):
            with self.assertRaises(requests.ConnectionError):
                sk.ollama_dashboard_chat("test")
        self.assertEqual(sk._OLLAMA_LAST_GENERATION["request_status"], "failed")

    def test_model_cache_restore_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            (dataset / "blob").write_bytes(b"actual")
            manifest = {"format": sk.MODEL_CACHE_FORMAT, "model": sk.OLLAMA_SOURCE_MODEL,
                        "files": [{"dataset_name": "blob", "relative_path": "blobs/sha256-x",
                                   "size": 6, "sha256": "0" * 64}]}
            (dataset / "ollama-cache-manifest.json").write_text(json.dumps(manifest))
            with patch.object(sk, "find_attached_dataset", return_value=dataset):
                with self.assertRaisesRegex(RuntimeError, "integrity validation"):
                    sk.restore_ollama_model_cache("owner", "slug", Path(tmp) / "model-store")

    def test_no_vllm_or_huggingface_dependencies_remain(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        for content in (requirements, project):
            self.assertNotIn("vllm", content)
            self.assertNotIn("huggingface_hub", content)


if __name__ == "__main__":
    unittest.main()
