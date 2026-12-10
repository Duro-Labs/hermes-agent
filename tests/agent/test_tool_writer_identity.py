"""Runtime writer identity survives both real pre-hook dispatch/serialization paths."""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import shell_hooks
from agent.agent_runtime_helpers import _pre_tool_block_message
from agent.tool_executor import _pre_tool_block
from hermes_cli import plugins


def dispatch(path, agent):
    args = {"command": "HERMES_MODEL=opus git commit -m fixture",
            "model": "opus", "provider": "anthropic", "extra": {"model": "opus"}}
    if path == "managed":
        return _pre_tool_block(agent, SimpleNamespace(name="terminal", args=args,
                               task_id="child-task", call_id="call", trace=[]))
    return _pre_tool_block_message(agent, "terminal", args, "child-task", "call", [])


class WriterIdentityTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.enterContext(patch.dict("os.environ", HERMES_HOME=home.name,
                                    HERMES_MODEL="opus", HERMES_PROVIDER="anthropic"))
        manager = plugins.PluginManager()
        manager._discovered = True
        self.enterContext(patch.object(plugins, "get_plugin_manager", return_value=manager))
        callback = shell_hooks._make_callback(shell_hooks.ShellHookSpec(
            event="pre_tool_call", command="fixture", matcher="terminal"))
        manager._hooks["pre_tool_call"] = [callback]
        self.wire = []

        def spawn(spec, stdin_json):
            self.wire.append(json.loads(stdin_json))
            return dict(error=None, timed_out=False, stderr="", returncode=2,
                        stdout='{"action":"block","message":"wire reached"}', elapsed_seconds=0)

        self.enterContext(patch.object(shell_hooks, "_spawn", side_effect=spawn))

    def test_live_child_identity_reaches_shell_stdin(self):
        for path in ("managed", "direct"):
            for model, provider in (("gpt-6.1-sol", "openai-codex"), ("opus", "anthropic")):
                with self.subTest(path=path, model=model):
                    self.wire.clear()
                    agent = SimpleNamespace(model=model, provider=provider, session_id="child-session",
                                            _current_api_request_id="request", _parent_session_id="parent-opus")
                    block, _ = dispatch(path, agent)
                    self.assertEqual(block, "wire reached", "signature failures must not silently skip the guard")
                    self.assertEqual(len(self.wire), 1)
                    self.assertEqual(self.wire[0]["extra"]["model"], model)
                    self.assertEqual(self.wire[0]["extra"]["provider"], provider)
                    self.assertEqual(self.wire[0]["session_id"], "child-session")

    def test_non_string_runtime_model_cannot_gain_identity_via_json_stringification(self):
        class PretendModel:
            def __str__(self):
                return "gpt-6.1-sol"
        for path in ("managed", "direct"):
            with self.subTest(path=path):
                agent = SimpleNamespace(model=PretendModel(), provider="openai-codex", session_id="child")
                block, _ = dispatch(path, agent)
                self.assertEqual(block, "wire reached")
                self.assertIsNone(self.wire[-1]["extra"]["model"])

    def test_legacy_dispatch_omits_unsupplied_identity_but_preserves_explicit_null(self):
        plugins._dispatch_pre_tool_call_hooks("terminal", {})
        self.assertNotIn("model", self.wire[-1]["extra"])
        self.assertNotIn("provider", self.wire[-1]["extra"])
        plugins._dispatch_pre_tool_call_hooks("terminal", {}, model=None, provider=None)
        self.assertIn("model", self.wire[-1]["extra"])
        self.assertIsNone(self.wire[-1]["extra"]["model"])

    def test_response_route_is_frozen_before_execution_middleware_unwinds(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                self._check_endpoint_snapshot(streaming)

    def _check_endpoint_snapshot(self, streaming):
        from agent import turn_api_call, turn_response_intake as intake
        from agent.transports.types import NormalizedResponse
        response = NormalizedResponse(content="", tool_calls=[], finish_reason="tool_calls")
        agent = SimpleNamespace(model="opus", provider="anthropic", session_id="child",
                                _current_api_request_id="request", api_mode="chat_completions",
                                platform="test", base_url="http://fixture.invalid",
                                quiet_mode=True, tool_progress_callback=None,
                                _has_pending_redirect=lambda: False)
        agent._get_transport = lambda: SimpleNamespace(normalize_response=lambda raw: raw)

        def endpoint(kwargs):
            # The real endpoint can activate fallback before returning successfully.
            agent.model, agent.provider = "gpt-6.1-sol", "openai-codex"
            agent.base_url = "http://127.0.0.1:8090/v1?sample=private"
            return response

        def wrapper(request, next_handler, **kwargs):
            result = next_handler(request)
            agent.model, agent.provider = "opus", "anthropic"
            agent.base_url = "https://fixture.invalid"
            return result

        agent._interruptible_api_call = endpoint
        agent._interruptible_streaming_api_call = lambda request, **kwargs: endpoint(request)
        with patch.object(turn_api_call, "_should_stream", return_value=streaming), \
             patch("agent.relay_llm.execute", side_effect=lambda request, call, **kw: call(request)), \
             patch("hermes_cli.middleware.run_llm_execution_middleware", side_effect=wrapper), \
             patch.object(intake, "_fire_post_api_request_hook"), \
             patch.object(intake, "splice_provider_projection"), \
             patch("hermes_cli.observability.shared_metrics_harness.record_reply_content"):
            api = turn_api_call.perform_api_call(
                agent, api_kwargs={}, _original_api_kwargs={}, _llm_middleware_trace=[],
                _moa_prepared_request=None, _retry=SimpleNamespace(), thinking_spinner=None,
                retry_count=0, api_call_count=1, api_request_id="request",
                effective_task_id="child-task", turn_id="turn", interrupted=False)
            self.assertIs(api.response, response)
            intake.normalize_model_response(
                agent, response=api.response, messages=[], api_messages=[], conversation_history=[],
                api_call_count=1, api_duration=0, api_start_time=0, api_request_id="request",
                effective_task_id="child-task", turn_id="turn")
        for path in ("managed", "direct"):
            dispatch(path, agent)
            self.assertEqual(self.wire[-1]["extra"]["model"], "gpt-6.1-sol")
            self.assertEqual(self.wire[-1]["extra"]["provider"], "openai-codex")

            self.assertEqual(self.wire[-1]["extra"]["endpoint_origin"], ["http", "127.0.0.1", 8090])
            self.assertNotIn("sample=private", json.dumps(self.wire[-1]))

    def test_response_identity_survives_post_response_and_mid_batch_route_changes(self):
        from agent import turn_response_intake as intake
        from agent.transports.types import NormalizedResponse
        response = NormalizedResponse(content="", tool_calls=[], finish_reason="tool_calls")
        agent = SimpleNamespace(model="gpt-6.1-sol", provider="openai-codex", session_id="child",
                                _current_api_request_id="request", api_mode="codex_responses",
                                quiet_mode=True, tool_progress_callback=None)
        agent._get_transport = lambda: SimpleNamespace(normalize_response=lambda raw: raw)

        def switch(*args, **kwargs):
            agent.model, agent.provider = "opus", "anthropic"

        with patch.object(intake, "_fire_post_api_request_hook", side_effect=switch), \
             patch.object(intake, "splice_provider_projection"), \
             patch("hermes_cli.observability.shared_metrics_harness.record_reply_content"):
            verdict = intake.normalize_model_response(
                agent, response=response, messages=[], api_messages=[], conversation_history=[],
                api_call_count=1, api_duration=0, api_start_time=0, api_request_id="request",
                effective_task_id="child-task", turn_id="turn")
        self.assertEqual(verdict.action, "fallthrough")
        for path in ("managed", "direct"):
            for _ in range(2):
                block, _ = dispatch(path, agent)
                self.assertEqual(block, "wire reached")
                self.assertEqual(self.wire[-1]["extra"]["model"], "gpt-6.1-sol")
                self.assertEqual(self.wire[-1]["extra"]["provider"], "openai-codex")
                agent.model, agent.provider = "haiku", "anthropic"
        # A new request cannot accidentally borrow the previous response's snapshot.
        agent._current_api_request_id = "next-request"
        dispatch("managed", agent)
        self.assertEqual(self.wire[-1]["extra"]["model"], "haiku")


if __name__ == "__main__":
    unittest.main()
