import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from kogniterm.core.agents.cli_agent import (
    CLIAgentChatRunner,
    _inject_kogniterm_mcp_bridge,
    build_agy_mcp_config,
    build_opencode_mcp_config,
)
from kogniterm.core.exceptions import UserConfirmationRequired
from kogniterm.core.mcp.kogniterm_bridge_server import (
    BRIDGE_SERVER_NAME,
    KogniTermMCPBridgeServer,
)


def _mcp_headers(token: str, thread_id: str | None = None) -> dict:
    h = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if thread_id:
        h["X-KogniTerm-Thread"] = thread_id
    return h


def test_bridge_auth_initialize_and_list_tools():
    async def _run():
        bridge = KogniTermMCPBridgeServer()
        url = await bridge.ensure_started()
        try:
            async with httpx.AsyncClient() as client:
                # Sin token -> 401
                r_unauth = await client.post(
                    url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                )
                assert r_unauth.status_code == 401

                # Con token inválido -> 401
                r_bad = await client.post(
                    url,
                    headers=_mcp_headers("wrong-token"),
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                )
                assert r_bad.status_code == 401

                # Initialize -> 200
                r_init = await client.post(
                    url,
                    headers=_mcp_headers(bridge.token),
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "pytest", "version": "1.0"},
                        },
                    },
                )
                assert r_init.status_code == 200
                init_body = r_init.json()
                assert init_body["result"]["serverInfo"]["name"] == BRIDGE_SERVER_NAME

                # tools/list -> incluye herramientas nativas (execute_command, etc.)
                r_list = await client.post(
                    url,
                    headers=_mcp_headers(bridge.token),
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                )
                assert r_list.status_code == 200
                tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
                assert "execute_command" in tool_names
        finally:
            await bridge.astop()

    asyncio.run(_run())


def test_bridge_call_tool_routes_to_bound_terminal_ui_and_renders_diff(monkeypatch):
    async def _run():
        bridge = KogniTermMCPBridgeServer()
        url = await bridge.ensure_started()
        try:
            ui_a = MagicMock()
            ui_a.is_tui = True
            ui_b = MagicMock()
            ui_b.is_tui = True

            fake_llm = MagicMock()
            fake_llm.skill_manager = None

            def fake_edit_tool(**kwargs):
                return {
                    "status": "success",
                    "path": kwargs.get("path", "demo.py"),
                    "applied_diff": "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-old\n+new\n",
                }

            fake_llm.get_tool.side_effect = lambda n: fake_edit_tool if n == "advanced_file_editor" else None
            fake_llm._invoke_tool_with_interrupt.side_effect = lambda tool, args, _ctx: tool(**args)

            bridge.bind_context(thread_id="thread-a", llm_service=fake_llm, terminal_ui=ui_a)
            bridge.bind_context(thread_id="thread-b", llm_service=fake_llm, terminal_ui=ui_b)

            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    url,
                    headers=_mcp_headers(bridge.token, thread_id="thread-a"),
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "advanced_file_editor",
                            "arguments": {"path": "demo.py", "action": "replace"},
                        },
                    },
                )
                assert resp.status_code == 200
                payload = resp.json()
                text = payload["result"]["content"][0]["text"]
                assert "demo.py" in text

            # La notificación y el diff se emitieron SOLO en ui_a (thread-a), no en ui_b
            assert ui_a.print_tool_notification.called
            assert ui_a.print_diff_applied.called
            assert not ui_b.print_tool_notification.called
        finally:
            await bridge.astop()

    asyncio.run(_run())


def test_bridge_execute_command_and_confirmation_use_approval_handler():
    async def _run():
        bridge = KogniTermMCPBridgeServer()
        url = await bridge.ensure_started()
        try:
            approval = MagicMock()
            approval.handle_command_approval.return_value = {
                "tool_message_content": "CMD_OK: hola mundo"
            }
            fake_llm = MagicMock()
            fake_llm.skill_manager = None

            bridge.bind_context(
                thread_id="t-cmd",
                llm_service=fake_llm,
                terminal_ui=MagicMock(),
                command_approval_handler=approval,
            )

            async with httpx.AsyncClient() as client:
                r_cmd = await client.post(
                    url,
                    headers=_mcp_headers(bridge.token, thread_id="t-cmd"),
                    json={
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "execute_command",
                            "arguments": {"command": "echo hola mundo"},
                        },
                    },
                )
                assert r_cmd.status_code == 200
                assert "CMD_OK: hola mundo" in r_cmd.json()["result"]["content"][0]["text"]
                approval.handle_command_approval.assert_called_once()

                # Ahora probar UserConfirmationRequired desde una herramienta de edición
                approval.handle_command_approval.reset_mock()
                approval.handle_command_approval.return_value = {
                    "tool_message_content": "DIFF_APPROVED"
                }

                def _needs_confirm(**kwargs):
                    raise UserConfirmationRequired(
                        message="Confirmar diff",
                        raw_tool_output={
                            "status": "requires_confirmation",
                            "path": "a.py",
                            "diff": "--- a/a.py\n+++ b/a.py\n+x=1\n",
                            "args": kwargs,
                        },
                    )

                fake_llm.get_tool.side_effect = lambda n: _needs_confirm if n == "file_update" else None
                fake_llm._invoke_tool_with_interrupt.side_effect = lambda tool, args, _ctx: tool(**args)

                r_edit = await client.post(
                    url,
                    headers=_mcp_headers(bridge.token, thread_id="t-cmd"),
                    json={
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "file_update",
                            "arguments": {"path": "a.py", "content": "x=1\n"},
                        },
                    },
                )
                assert r_edit.status_code == 200
                assert "DIFF_APPROVED" in r_edit.json()["result"]["content"][0]["text"]
                _, kwargs = approval.handle_command_approval.call_args
                assert kwargs["is_file_update_confirmation"] is True
                assert kwargs["tool_name"] == "file_update"
        finally:
            await bridge.astop()

    asyncio.run(_run())


def test_cli_agent_injects_bridge_for_both_engines_and_sets_prompt(monkeypatch):
    async def _run():
        monkeypatch.delenv("KOGNITERM_DISABLE_MCP_BRIDGE", raising=False)
        existing = {"custom": {"command": "echo", "args": ["1"]}}

        agy_merged = await _inject_kogniterm_mcp_bridge(
            existing, engine="antigravity", thread_id="tid-123"
        )
        assert BRIDGE_SERVER_NAME in agy_merged
        assert agy_merged[BRIDGE_SERVER_NAME]["headers"]["X-KogniTerm-Thread"] == "tid-123"

        agy_cfg = build_agy_mcp_config(agy_merged)
        assert BRIDGE_SERVER_NAME in agy_cfg["mcpServers"]
        assert agy_cfg["mcpServers"][BRIDGE_SERVER_NAME]["url"].endswith("/mcp")

        oc_merged = await _inject_kogniterm_mcp_bridge(
            existing, engine="opencode", thread_id="tid-123"
        )
        assert BRIDGE_SERVER_NAME in oc_merged
        assert "X-KogniTerm-Thread" not in oc_merged[BRIDGE_SERVER_NAME]["headers"]

        oc_cfg = build_opencode_mcp_config(oc_merged)
        assert BRIDGE_SERVER_NAME in oc_cfg["mcp"]["servers"]
        assert oc_cfg["mcp"]["servers"][BRIDGE_SERVER_NAME]["type"] == "remote"
        assert oc_cfg["mcp"]["servers"][BRIDGE_SERVER_NAME]["url"].endswith("/mcp")

        # Verificar opt-out por variable de entorno
        monkeypatch.setenv("KOGNITERM_DISABLE_MCP_BRIDGE", "1")
        disabled_merged = await _inject_kogniterm_mcp_bridge(
            existing, engine="antigravity", thread_id="tid-123"
        )
        assert BRIDGE_SERVER_NAME not in disabled_merged

        # Verificar que el system prompt incluye la directiva prioritaria cuando está habilitado
        monkeypatch.delenv("KOGNITERM_DISABLE_MCP_BRIDGE", raising=False)
        chat_runner = CLIAgentChatRunner(engine="antigravity")
        sp = chat_runner._build_system_prompt("edita el archivo")
        assert "SERVIDOR MCP `kogniterm`" in sp
        assert "execute_command" in sp
        assert "super_agent" in sp

        from kogniterm.core.mcp.kogniterm_bridge_server import get_kogniterm_mcp_bridge

        await get_kogniterm_mcp_bridge().astop()

    asyncio.run(_run())


def test_call_agent_blocks_cli_recursion_and_supports_super_agent(monkeypatch):
    tool_path = (
        Path(__file__).resolve().parent.parent
        / "kogniterm"
        / "skills"
        / "bundled"
        / "call-agent"
        / "scripts"
        / "tool.py"
    )
    spec = importlib.util.spec_from_file_location("_test_call_agent_mod", str(tool_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # 1. Debe bloquear recursión hacia motores CLI externos
    for forbidden in ("antigravity", "agy", "opencode", "oc"):
        res = mod.call_agent_skill(agent_name=forbidden, task="hacer algo")
        assert "Error de Delegación" in res
        assert "recursión" in res

    # 2. Debe invocar create_super_agent cuando agent_name == 'super_agent'
    fake_runner = MagicMock()
    fake_runner.invoke.return_value = {
        "messages": [SimpleNamespace(content="Resultado del SuperAgent nativo")]
    }
    import kogniterm.core.agents.super_agent as super_agent_mod

    monkeypatch.setattr(super_agent_mod, "create_super_agent", lambda *a, **kw: fake_runner)
    res_super = mod.call_agent_skill(agent_name="super_agent", task="analizar repo")
    assert "Resultado del SuperAgent nativo" in res_super
    fake_runner.invoke.assert_called_once()
