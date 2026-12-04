import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from scripts import strata_kaggle as sk


class VllmKaggleTests(unittest.TestCase):

    def test_notebook_keeps_all_original_21_cells_and_ids(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        self.assertEqual(len(notebook["cells"]), 21)
        self.assertEqual([cell.get("id") for cell in notebook["cells"]], [
            "welcome", "config", "auth", "load", "restore", "cache", "plan",
            "launchplan", "launch", "start", "verify", "testapi", "upload",
            "savecache", "opencode", "printconfig", "monitor-title",
            "monitor-six-hours", "monitor-note", None, None
        ])
        self.assertEqual([cell["cell_type"] for cell in notebook["cells"]], [
            "markdown", "code", "markdown", "code", "markdown", "code",
            "markdown", "code", "markdown", "code", "markdown", "code",
            "markdown", "code", "markdown", "code", "markdown", "code",
            "markdown", "markdown", "code"
        ])

    def test_notebook_contains_explicit_opencode_desktop_smoke_test(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cells = {cell.get("id"): "".join(cell.get("source", [])) for cell in notebook["cells"]}
        self.assertIn("opencode models", cells["printconfig"])
        self.assertIn("vllm-kaggle/qwen3-6-35b-a3b-fp8", cells["printconfig"])
        self.assertIn("opencode run --model vllm-kaggle/qwen3-6-35b-a3b-fp8", cells["printconfig"])
        self.assertIn("PASS only after this desktop command succeeds", cells["opencode"])
        self.assertIn("Qwen/Qwen3.6-35B-A3B-FP8", cells["config"])

    def test_all_notebook_code_cells_are_valid_python(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", []))
                compile(source, f"notebook-cell-{index}", "exec")

    def test_notebook_clones_correct_repository(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        sources = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("https://github.com/rupenkashyap99-sys/Vllm-qwen-launcher.git", sources)
        self.assertNotIn("devzonex-" + "strata-kaggle", sources)

    def test_helper_has_no_legacy_engine_commands(self):
        helper_path = Path(__file__).resolve().parents[1] / "scripts" / "strata_kaggle.py"
        source = helper_path.read_text(encoding="utf-8").lower()
        for legacy in ("stra" + "ta launch", "STRA" + "TA_ROOT", "STRA" + "TA_BIN", "sk-" + "strata",
                       "devzonex-" + "strata-kaggle", "strata-runtime-" + "cache.bin"):
            self.assertNotIn(legacy, source)

    def test_secret_redaction(self):
        sample = "Authorization: Bearer super-secret VLLM_API_KEY=secret-value --api-key hidden KAGGLE_API_TOKEN=token"
        safe = sk.redact(sample)
        for secret in ("super-secret", "secret-value", "hidden", "token"):
            self.assertNotIn(secret, safe)
        self.assertIn("<redacted>", safe)

    def test_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.bin"
            path.write_bytes(b"vllm")
            self.assertEqual(sk._sha256(path), hashlib.sha256(b"vllm").hexdigest())

    def test_model_config_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(json.dumps({
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {"max_position_embeddings": 262144},
                "quantization_config": {"quant_method": "fp8"}
            }), encoding="utf-8")
            (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            weights = root / "layers-0.safetensors"
            with weights.open("wb") as handle:
                handle.truncate(1024**3)
            info = sk.verify_model_config(root, "Qwen/Qwen3.6-35B-A3B-FP8", 65536, "fp8")
            self.assertEqual(info["model_type"], "qwen3_5_moe")
            self.assertEqual(info["native_context"], 262144)
            with self.assertRaisesRegex(RuntimeError, "exceeds native context"):
                sk.verify_model_config(root, "Qwen/Qwen3.6-35B-A3B-FP8", 300000, "fp8")

    def test_tensor_parallel_auto_selects_fitting_size(self):
        inventory = [
            {"index": i, "name": "GPU", "memory_total_mib": 24576,
             "compute_capability": "8.0"} for i in range(4)
        ]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            tp, ids = sk.validate_tensor_parallel(1, True, 0.9)
        self.assertEqual(tp, 4)
        self.assertEqual(ids, [0, 1, 2, 3])

    def test_tensor_parallel_manual_does_not_fallback(self):
        inventory = [
            {"index": i, "name": "T4", "memory_total_mib": 16384,
             "compute_capability": "7.5"} for i in range(2)
        ]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            with self.assertRaisesRegex(RuntimeError, "no fallback"):
                sk.validate_tensor_parallel(1, False, 0.9)

    def test_tensor_parallel_rejects_unsupported_compute_capability(self):
        inventory = [{"index": 0, "name": "P100", "memory_total_mib": 16384,
                      "compute_capability": "6.0"}]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            with self.assertRaisesRegex(RuntimeError, "No TP size"):
                sk.validate_tensor_parallel(1, True, 0.9)

    def test_api_key_generation_is_private(self):
        with tempfile.TemporaryDirectory() as td:
            key_file = Path(td) / "api-key"
            with patch.object(sk, "API_KEY_FILE", key_file), patch.dict(os.environ, {}, clear=True):
                key = sk.ensure_api_key()
                self.assertGreaterEqual(len(key), 40)
                self.assertEqual(key_file.read_text().strip(), key)
                self.assertEqual(key_file.stat().st_mode & 0o777, 0o600)
                self.assertEqual(sk._read_key(), key)

    def test_cache_restore_rejects_wrong_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "input" / "owner" / "cache"
            ds.mkdir(parents=True)
            (ds / "manifest.json").write_text(json.dumps({
                "format": sk.MODEL_CACHE_FORMAT, "model_id": "wrong/model",
                "files": [{"dataset_name": "file", "relative_path": "config.json", "size": 2}]
            }), encoding="utf-8")
            (ds / "file").write_text("{}", encoding="utf-8")
            with patch.object(sk, "INPUT_ROOT", root / "input"):
                with self.assertRaisesRegex(RuntimeError, "does not match MODEL_ID"):
                    sk.restore_model_cache("owner", "cache", root / "model", model_id="right/model")

    def test_cache_restore_verifies_hash_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "input" / "owner" / "cache"
            ds.mkdir(parents=True)
            payload = b"model-file"
            (ds / "part").write_bytes(payload)
            manifest = {"format": sk.MODEL_CACHE_FORMAT, "model_id": "org/model",
                        "files": [{"dataset_name": "part", "relative_path": "config.json",
                                   "size": len(payload), "sha256": "bad-hash"}]}
            (ds / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(sk, "INPUT_ROOT", root / "input"):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    sk.restore_model_cache("owner", "cache", root / "model", model_id="org/model")

    def test_copy_verified_replaces_same_size_stale_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, target = root / "source", root / "target"
            source.write_bytes(b"correct")
            target.write_bytes(b"stale!!")
            copied, changed = sk._copy_verified(source, target)
            self.assertEqual(target.read_bytes(), b"correct")
            self.assertEqual(copied, 7)
            self.assertTrue(changed)

    def test_copy_verified_reports_progress(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, target = root / "source", root / "target"
            source.write_bytes(b"verified")
            events = []
            sk._copy_verified(source, target, lambda amount, path, event: events.append((amount, event)))
            self.assertEqual(target.read_bytes(), b"verified")
            self.assertEqual(sum(n for n, event in events if event == "progress"), 8)
            self.assertEqual(events[0][1], "start")
            self.assertEqual(events[-1][1], "complete")

    def test_vllm_launch_command_contains_tp_and_api_auth(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            with patch.object(sk, "validate_tensor_parallel", return_value=(2, [0, 1])), \
                 patch.object(sk, "verify_model_config", return_value={"weight_size_gb": 37.5}), \
                 patch.object(sk, "VLLM_LOG", root / "vllm.log"), \
                 patch.object(sk.subprocess, "Popen") as popen:
                sk.launch_vllm("org/model", root, 65536, 2, False, 0.9, 2, "fp8", 8000, "secret")
                command = popen.call_args.args[0]
                launch_env = popen.call_args.kwargs["env"]
                self.assertEqual(command[:2], ["vllm", "serve"])
                self.assertNotIn("--api-key", command)
                self.assertEqual(launch_env["VLLM_API_KEY"], "secret")
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                self.assertIn("--served-model-name", command)
                self.assertEqual(command[command.index("--served-model-name") + 1], "org/model")
                self.assertIn("--tensor-parallel-size", command)
                self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "2")
                self.assertEqual(sk.last_selected_gpu_ids(), [0, 1])

    def test_opencode_provider_configuration_uses_current_schema_and_model_alias(self):
        value = sk.opencode_config_snippet("https://sample.trycloudflare.com", "Qwen/Qwen3.6-35B-A3B-FP8")
        parsed = json.loads(value)
        provider = parsed["providers"]["vllm-kaggle"]
        self.assertEqual(provider["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(provider["settings"]["baseURL"], "https://sample.trycloudflare.com/v1")
        self.assertEqual(provider["settings"]["apiKey"], "{env:VLLM_API_KEY}")
        self.assertEqual(parsed["model"], "vllm-kaggle/qwen3-6-35b-a3b-fp8")
        model = provider["models"]["qwen3-6-35b-a3b-fp8"]
        self.assertEqual(model["modelID"], "Qwen/Qwen3.6-35B-A3B-FP8")
        self.assertEqual(model["limit"]["context"], 65536)
        self.assertTrue(model["capabilities"]["tools"])

    def test_gpu_auto_selection_skips_first_device_when_later_gpu_has_more_vram(self):
        inventory = [
            {"index": 0, "name": "small GPU", "memory_total_mib": 16384, "memory_free_mib": 15000, "compute_capability": "8.0"},
            {"index": 1, "name": "large GPU", "memory_total_mib": 81920, "memory_free_mib": 76000, "compute_capability": "8.0"},
        ]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            tp, gpu_ids = sk.validate_tensor_parallel(1, True, 0.90, 37.5)
        self.assertEqual(tp, 1)
        self.assertEqual(gpu_ids, [1])

    def test_manual_tensor_parallel_can_select_non_contiguous_compatible_gpus(self):
        inventory = [
            {"index": 0, "name": "GPU0", "memory_total_mib": 49152, "memory_free_mib": 40000, "compute_capability": "8.0"},
            {"index": 1, "name": "GPU1", "memory_total_mib": 16384, "memory_free_mib": 12000, "compute_capability": "8.0"},
            {"index": 2, "name": "GPU2", "memory_total_mib": 49152, "memory_free_mib": 40000, "compute_capability": "8.0"},
        ]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            tp, gpu_ids = sk.validate_tensor_parallel(2, False, 0.90, 37.5)
        self.assertEqual(tp, 2)
        self.assertEqual(gpu_ids, [0, 2])


    def test_local_api_auth_gate_requires_401_and_authenticated_model(self):
        unauth = MagicMock(status_code=401)
        auth = MagicMock(ok=True, status_code=200)
        auth.json.return_value = {"data": [{"id": "org/model"}]}
        with patch("requests.get", side_effect=[unauth, auth]), patch.object(sk, "_read_key", return_value="secret"):
            result = sk.verify_local_api_auth(8000, "org/model")
        self.assertEqual(result["unauthenticated_status"], 401)
        self.assertEqual(result["models"], ["org/model"])

    def test_cloudflared_system_binary_is_copied_to_launcher_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "system-cloudflared"
            target = root / "local" / "cloudflared"
            source.write_bytes(b"cloudflared-binary")
            with patch.object(sk, "CLOUDFLARED_BIN", target), \
                 patch.object(sk.shutil, "which", return_value=str(source)), \
                 patch.object(sk, "run_command") as run:
                sk.install_cloudflared_if_missing()
            run.assert_called_once_with([str(target), "--version"], timeout=60)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertTrue(target.stat().st_mode & 0o111)

    def test_incomplete_huggingface_snapshot_is_not_a_cache_hit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(sk._cached_model_path(root))
            with (root / "model.safetensors").open("wb") as handle:
                handle.truncate(1024**3)
            self.assertEqual(sk._cached_model_path(root), root)

    def test_public_gateway_blocks_unprotected_vllm_endpoints(self):
        self.assertTrue(sk._public_path_allowed("/health"))
        self.assertTrue(sk._public_path_allowed("/v1/models"))
        self.assertTrue(sk._public_path_allowed("/v1/chat/completions?stream=true"))
        for path in ("/invocations", "/metrics", "/docs", "/openapi.json", "/version",
                     "/v1/../invocations", "/v1/%2e%2e/invocations",
                     "/v1%2finvocations", "/v1\\\\..\\\\invocations",
                     "/%2fv1/models", "/v1/%5cinvocations"):
            self.assertFalse(sk._public_path_allowed(path))

    def test_quick_tunnel_uses_http2_ipv4_and_verifies_public_health(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "cloudflared.log"
            process = MagicMock()
            process.poll.return_value = None

            def start_process(command, **kwargs):
                kwargs["stdout"].write("INF quick tunnel https://abc-123.trycloudflare.com\n")
                kwargs["stdout"].flush()
                return process

            with patch("requests.get", return_value=MagicMock(ok=True)), \
                 patch.object(sk, "start_public_proxy", return_value=8123), \
                 patch.object(sk, "install_cloudflared_if_missing"), \
                 patch.object(sk, "CLOUDFLARED_BIN", Path(td) / "cloudflared"), \
                 patch.object(sk.subprocess, "Popen", side_effect=start_process) as popen, \
                 patch.object(sk.time, "sleep"):
                url = sk.start_quick_tunnel(log_path=log_path, api_port=8000)

            command = popen.call_args.args[0]
            self.assertEqual(url, "https://abc-123.trycloudflare.com")
            self.assertIn("--protocol", command)
            self.assertEqual(command[command.index("--protocol") + 1], "http2")
            self.assertIn("--edge-ip-version", command)
            self.assertEqual(command[command.index("--edge-ip-version") + 1], "4")

    def test_cloudflare_url_detection(self):
        self.assertEqual(sk._extract_tunnel_url("ready https://abc-123.trycloudflare.com"),
                         "https://abc-123.trycloudflare.com")
        self.assertIsNone(sk._extract_tunnel_url("no url"))

    def test_run_streaming_captures_output(self):
        output = io.StringIO()
        import sys
        with contextlib.redirect_stdout(output):
            result = sk.run_streaming([sys.executable, "-c", "print('vllm-stream-ok')"], timeout=10)
        self.assertIn("vllm-stream-ok", result.stdout)
        self.assertIn("vllm-stream-ok", output.getvalue())

    def test_dashboard_tps_uses_real_counter_delta_and_handles_first_sample(self):
        sk._DASHBOARD_TPS_SNAPSHOTS.clear()
        first = sk._dashboard_generation_tps("test-session", {"vllm:generation_tokens_total": 100}, now=10.0)
        second = sk._dashboard_generation_tps("test-session", {"vllm:generation_tokens_total": 160}, now=13.0)
        self.assertIsNone(first)
        self.assertAlmostEqual(second, 20.0)
        reset = sk._dashboard_generation_tps("test-session", {"vllm:generation_tokens_total": 5}, now=16.0)
        self.assertIsNone(reset)
        sk._DASHBOARD_TPS_SNAPSHOTS.clear()

    def test_metrics_parser_returns_real_metrics(self):
        response = MagicMock(ok=True, text="# HELP vllm:prompt_tokens_total test\nvllm:prompt_tokens_total 12\nvllm:num_requests_running 1\n")
        with patch("requests.get", return_value=response):
            with patch.object(sk, "_read_key", return_value="test-key"):
                result = sk.read_vllm_metrics()
        self.assertTrue(result["available"])
        self.assertEqual(result["metrics"]["vllm:prompt_tokens_total"], 12.0)

    def test_tp_participation_requires_each_gpu(self):
        inventory = [{"index": 0, "name": "GPU0", "memory_used_mib": 3000, "utilization_percent": 10},
                     {"index": 1, "name": "GPU1", "memory_used_mib": 2500, "utilization_percent": 12}]
        with patch.object(sk, "_gpu_inventory", return_value=inventory):
            result = sk.verify_tensor_parallel_participation([0, 1])
        self.assertEqual(set(result), {"0", "1"})
        with patch.object(sk, "_gpu_inventory", return_value=[inventory[0], {**inventory[1], "memory_used_mib": 0}]):
            with self.assertRaisesRegex(RuntimeError, "could not be confirmed"):
                sk.verify_tensor_parallel_participation([0, 1])


    def test_dashboard_routes_are_allowlisted_but_metrics_remain_private(self):
        for path in ("/", "/dashboard", "/dashboard/login", "/dashboard/status",
                     "/dashboard/chat", "/health", "/v1/models"):
            self.assertTrue(sk._public_path_allowed(path), path)
        for path in ("/metrics", "/docs", "/openapi.json", "/invocations",
                     "/dashboard/unknown", "/v1/../metrics"):
            self.assertFalse(sk._public_path_allowed(path), path)

    def test_dashboard_requires_api_key_and_issues_expiring_session(self):
        with patch.object(sk, "_read_key", return_value="correct-api-key"):
            self.assertIsNone(sk._dashboard_login("wrong-api-key"))
            token = sk._dashboard_login("correct-api-key")
            self.assertIsNotNone(token)
            self.assertTrue(sk._dashboard_session_valid(token))
            sk._DASHBOARD_SESSIONS[token] = 0
            self.assertFalse(sk._dashboard_session_valid(token))
            self.assertNotIn(token, sk._DASHBOARD_SESSIONS)

    def test_dashboard_html_contains_locked_login_and_chat_ui(self):
        self.assertIn("type=\"password\"", sk._DASHBOARD_HTML)
        self.assertIn("/dashboard/login", sk._DASHBOARD_HTML)
        self.assertIn("Model chat", sk._DASHBOARD_HTML)
        self.assertIn("LIVE OUTPUT SPEED", sk._DASHBOARD_HTML)
        self.assertIn("/dashboard/status", sk._DASHBOARD_HTML)
        self.assertIn("/dashboard/chat", sk._DASHBOARD_HTML)
        self.assertNotIn("correct-api-key", sk._DASHBOARD_HTML)

    def test_dashboard_chat_keeps_api_key_server_side_and_supports_history(self):
        models = MagicMock(ok=True)
        models.json.return_value = {"data": [{"id": "org/model"}]}
        completion = MagicMock(ok=True)
        completion.json.return_value = {"choices": [{"message": {"content": "Hello from Qwen"}}]}
        with patch("requests.get", return_value=models), \
             patch("requests.post", return_value=completion) as post, \
             patch.object(sk, "_read_key", return_value="private-api-key"):
            answer = sk._dashboard_chat(
                "Continue", history=[{"role": "user", "content": "Hi"},
                                     {"role": "assistant", "content": "Hello"}]
            )
        self.assertEqual(answer, "Hello from Qwen")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"][-1], {"role": "user", "content": "Continue"})
        self.assertEqual(len(payload["messages"]), 3)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer private-api-key")


if __name__ == "__main__":
    unittest.main()
