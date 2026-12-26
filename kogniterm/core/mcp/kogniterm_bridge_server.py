"""
Servidor MCP HTTP local (in-process) de KogniTerm para motores CLI externos
(`antigravity` / `agy` y `opencode`).

Expone las herramientas nativas de KogniTerm (edición con diffs, ejecución en
terminal PTY con streaming, memoria, skills y delegación a SuperAgent /
subagentes) directamente desde el mismo proceso Python para que cada llamada
use el `terminal_ui` y `command_approval_handler` activos de la sesión.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
import uvicorn

from mcp import types as mcp_types
from mcp.server.lowlevel import Server as MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

logger = logging.getLogger("kogniterm.mcp_bridge")

BRIDGE_SERVER_NAME = "kogniterm"

# Herramientas de edición que pueden requerir confirmación / mostrar diff
_FILE_EDIT_TOOLS = frozenset({
    "advanced_file_editor",
    "advanced_file_editor_tool",
    "file_update",
    "file_update_tool",
    "file_operations",
    "file_operations_tool",
    "write_file",
    "write_file_tool",
    "edit_file",
    "replace_all_file",
    "create_file",
    "delete_file",
    "delete_file_tool",
})

# Herramientas de ejecución de comandos en terminal PTY
_COMMAND_TOOLS = frozenset({
    "execute_command",
    "execute_command_tool",
})


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _normalize_input_schema(raw_params: Any) -> Dict[str, Any]:
    """Asegura un JSON Schema válido de tipo object para MCP `Tool.inputSchema`."""
    if isinstance(raw_params, dict):
        schema = dict(raw_params)
        if schema.get("type") != "object":
            schema["type"] = "object"
        schema.setdefault("properties", {})
        return schema
    return {"type": "object", "properties": {}}


def _collect_native_tool_schemas(llm_service: Any) -> List[Dict[str, Any]]:
    """
    Recolecta los esquemas LiteLLM/OpenAI de todas las herramientas nativas de
    KogniTerm (capabilities + task_tracker + skills), excluyendo las herramientas
    de servidores MCP externos (que `agy` y `opencode` ya cargan directamente).
    """
    from kogniterm.core.ai_cli_bridge.tool_registry_adapter import ToolRegistryAdapter
    from kogniterm.core.utils.tool_utils import (
        convert_langchain_tool_to_litellm,
        sanitize_tool_name,
    )

    adapter = ToolRegistryAdapter()
    if llm_service is not None:
        adapter.bind_llm_service(llm_service)

    # Recolectar capabilities + custom (task_tracker) sin pasar por MCPManager
    base_schemas: List[Dict[str, Any]] = list(adapter._registry.get_schemas_for_litellm())
    existing: set = {
        s.get("function", {}).get("name")
        for s in base_schemas
        if isinstance(s, dict) and s.get("function", {}).get("name")
    }

    for name, schema in adapter._custom_schemas.items():
        if name not in existing:
            base_schemas.append(schema)
            existing.add(name)

    # Integrar herramientas de skills cargadas en SkillManager
    skill_manager = getattr(llm_service, "skill_manager", None) if llm_service is not None else None
    if skill_manager is not None:
        try:
            tools = skill_manager.get_tools()
        except Exception as exc:
            logger.debug("Error obteniendo tools de skill_manager: %s", exc)
            tools = []
        for tool in tools:
            raw_name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if not raw_name:
                continue
            clean_name = sanitize_tool_name(raw_name)
            if raw_name in existing or clean_name in existing:
                continue
            try:
                schema = convert_langchain_tool_to_litellm(tool)
                fn_name = schema.get("function", {}).get("name")
                if not fn_name or fn_name in existing:
                    continue
                base_schemas.append(schema)
                existing.add(fn_name)
            except Exception as exc:
                logger.debug("Error convirtiendo esquema de skill %s: %s", raw_name, exc)

    # Incluir también cualquier herramienta nativa presente en llm_service.tool_map
    # que no pertenezca a un servidor MCP externo
    external_mcp_names: set = set()
    try:
        from kogniterm.core.mcp.mcp_manager import MCPManager

        mcp_mgr = MCPManager.get_instance()
        for t in getattr(mcp_mgr, "active_tools", []) or []:
            rn = getattr(t, "name", None) or getattr(t, "__name__", None)
            if rn:
                external_mcp_names.add(rn)
                external_mcp_names.add(sanitize_tool_name(rn))
    except Exception:
        pass

    tool_map = getattr(llm_service, "tool_map", None) if llm_service is not None else None
    if isinstance(tool_map, dict):
        for tname, tool in tool_map.items():
            if tname in existing or tname in external_mcp_names:
                continue
            clean_name = sanitize_tool_name(tname)
            if clean_name in existing or clean_name in external_mcp_names:
                continue
            try:
                schema = convert_langchain_tool_to_litellm(tool)
                fn_name = schema.get("function", {}).get("name")
                if not fn_name or fn_name in existing or fn_name in external_mcp_names:
                    continue
                base_schemas.append(schema)
                existing.add(fn_name)
            except Exception as exc:
                logger.debug("Error convirtiendo esquema de tool_map %s: %s", tname, exc)

    return base_schemas


@dataclass
class BridgeSessionContext:
    """Contexto vivo de una sesión KogniTerm (UI, aprobaciones y LLMService)."""

    thread_id: str
    llm_service: Any = None
    terminal_ui: Any = None
    command_approval_handler: Any = None
    interrupt_queue: Any = None
    updated_at: float = field(default_factory=time.monotonic)


class _BearerAndThreadMiddleware:
    """Valida el token Bearer y propaga el `thread_id` (header o query) al contexto."""

    def __init__(self, app: ASGIApp, token: str, thread_var: Any) -> None:
        self.app = app
        self.token = token
        self.thread_var = thread_var

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])
        }
        auth = headers.get("authorization", "")
        expected = f"Bearer {self.token}"
        if not secrets.compare_digest(auth, expected):
            resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
            await resp(scope, receive, send)
            return

        thread_id = headers.get("x-kogniterm-thread", "").strip()
        if not thread_id:
            qs = (scope.get("query_string") or b"").decode("utf-8", errors="ignore")
            for part in qs.split("&"):
                if part.startswith("thread_id="):
                    thread_id = part.split("=", 1)[1].strip()
                    break

        reset_tok = self.thread_var.set(thread_id or None)
        try:
            await self.app(scope, receive, send)
        finally:
            self.thread_var.reset(reset_tok)


class KogniTermMCPBridgeServer:
    """
    Servidor MCP Streamable-HTTP en proceso que puentea las herramientas nativas
    de KogniTerm (y SuperAgent/subagentes) hacia Antigravity CLI y OpenCode CLI.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contexts: Dict[str, BridgeSessionContext] = {}
        self._latest_thread_id: Optional[str] = None
        self._token: str = secrets.token_urlsafe(24)
        self._port: Optional[int] = None
        self._uvicorn_server: Optional[uvicorn.Server] = None
        self._server_task: Optional[asyncio.Task] = None
        self._start_lock: Optional[asyncio.Lock] = None

        import contextvars

        self._current_thread_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "kogniterm_mcp_bridge_thread_id", default=None
        )

    @property
    def token(self) -> str:
        return self._token

    @property
    def is_running(self) -> bool:
        return (
            self._port is not None
            and self._server_task is not None
            and not self._server_task.done()
        )

    @property
    def base_url(self) -> str:
        if self._port is None:
            raise RuntimeError("KogniTermMCPBridgeServer no está iniciado.")
        return f"http://127.0.0.1:{self._port}/mcp"

    def get_mcp_server_entry(self, thread_id: Optional[str] = None) -> Dict[str, Any]:
        """Devuelve la configuración MCP lista para inyectar en `mcp_servers`."""
        headers = {"Authorization": f"Bearer {self._token}"}
        if thread_id:
            headers["X-KogniTerm-Thread"] = thread_id
        return {
            "transport": "http",
            "url": self.base_url,
            "headers": headers,
        }

    def bind_context(
        self,
        thread_id: str,
        llm_service: Any = None,
        terminal_ui: Any = None,
        command_approval_handler: Any = None,
        interrupt_queue: Any = None,
    ) -> None:
        """Registra o actualiza el contexto vivo para un `thread_id`."""
        tid = (thread_id or "default").strip()
        with self._lock:
            self._contexts[tid] = BridgeSessionContext(
                thread_id=tid,
                llm_service=llm_service,
                terminal_ui=terminal_ui,
                command_approval_handler=command_approval_handler,
                interrupt_queue=interrupt_queue,
            )
            self._latest_thread_id = tid

    def unbind_context(self, thread_id: str) -> None:
        with self._lock:
            self._contexts.pop(thread_id, None)
            if self._latest_thread_id == thread_id:
                self._latest_thread_id = (
                    max(self._contexts.values(), key=lambda c: c.updated_at).thread_id
                    if self._contexts
                    else None
                )

    def _resolve_context(self) -> Optional[BridgeSessionContext]:
        tid = self._current_thread_var.get()
        with self._lock:
            if tid and tid in self._contexts:
                return self._contexts[tid]
            if self._latest_thread_id and self._latest_thread_id in self._contexts:
                return self._contexts[self._latest_thread_id]
            if self._contexts:
                return max(self._contexts.values(), key=lambda c: c.updated_at)
        return None

    def _list_tools_sync(self) -> List[mcp_types.Tool]:
        ctx = self._resolve_context()
        llm_service = ctx.llm_service if ctx else None
        raw_schemas = _collect_native_tool_schemas(llm_service)

        tools_out: List[mcp_types.Tool] = []
        seen: set = set()
        for item in raw_schemas:
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            description = str(fn.get("description") or f"Herramienta nativa de KogniTerm: {name}")
            input_schema = _normalize_input_schema(fn.get("parameters"))
            tools_out.append(
                mcp_types.Tool(
                    name=name,
                    description=description,
                    inputSchema=input_schema,
                )
            )
        return tools_out

    def _execute_tool_sync(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        ctx: Optional[BridgeSessionContext],
    ) -> Tuple[str, bool]:
        """
        Ejecuta una herramienta nativa de KogniTerm usando `ToolExecutor` y
        `CommandApprovalHandler` para conservar diffs, streaming PTY y aprobaciones
        en la TUI/Web UI. Devuelve `(texto_resultado, is_error)`.
        """
        from kogniterm.core.agents.tool_executor import ToolExecutor
        from kogniterm.core.exceptions import UserConfirmationRequired

        args = dict(arguments or {})
        llm_service = ctx.llm_service if ctx else None
        terminal_ui = ctx.terminal_ui if ctx else None
        approval_handler = ctx.command_approval_handler if ctx else None
        tool_call_id = f"mcp_{uuid.uuid4().hex[:10]}"

        # Asegurar que task_tracker tenga el contexto de UI enlazado
        if tool_name == "task_tracker":
            try:
                from kogniterm.core.ai_cli_bridge.tool_registry_adapter import (
                    bind_task_tracker_context,
                )

                bind_task_tracker_context(terminal_ui=terminal_ui, llm_service=llm_service)
            except Exception:
                pass

        # 1. Caso execute_command con CommandApprovalHandler (confirmación + PTY en vivo)
        if tool_name in _COMMAND_TOOLS and approval_handler is not None:
            command_str = str(args.get("command") or "").strip()
            if command_str:
                try:
                    res_dict = approval_handler.handle_command_approval(
                        command_to_execute=command_str,
                        tool_name=tool_name,
                        original_tool_args=args,
                    )
                    if isinstance(res_dict, dict):
                        content = (
                            res_dict.get("tool_message_content")
                            or res_dict.get("output")
                            or res_dict.get("message")
                            or json.dumps(res_dict, ensure_ascii=False)
                        )
                        return str(content), False
                    return str(res_dict), False
                except Exception as exc:
                    logger.warning(
                        "Error ejecutando %s vía CommandApprovalHandler, fallback a ToolExecutor: %s",
                        tool_name,
                        exc,
                    )

        # 2. Ejecución estándar vía ToolExecutor (muestra notificaciones, diffs y streaming PTY)
        tc = {"name": tool_name, "args": args, "id": tool_call_id}
        _, result_content, exc = ToolExecutor.execute_single_tool(
            tc=tc,
            llm_service=llm_service,
            terminal_ui=terminal_ui,
            delegation_context=None,
        )

        # 3. Manejo de confirmación interactiva (diffs de edición, python_executor, plan_creation)
        if isinstance(exc, UserConfirmationRequired):
            raw_out = getattr(exc, "raw_tool_output", None)
            if approval_handler is not None:
                try:
                    res_dict = approval_handler.handle_command_approval(
                        command_to_execute=str(
                            args.get("command")
                            or args.get("path")
                            or tool_name
                        ),
                        is_file_update_confirmation=(tool_name in _FILE_EDIT_TOOLS),
                        tool_name=tool_name,
                        raw_tool_output=raw_out,
                        original_tool_args=args,
                    )
                    if isinstance(res_dict, dict):
                        content = (
                            res_dict.get("tool_message_content")
                            or res_dict.get("output")
                            or res_dict.get("message")
                            or json.dumps(res_dict, ensure_ascii=False)
                        )
                        return str(content), False
                    return str(res_dict), False
                except Exception as app_exc:
                    logger.error("Error en CommandApprovalHandler para %s: %s", tool_name, app_exc)
                    return f"Error durante la confirmación de {tool_name}: {app_exc}", True

            # Sin approval_handler (modo headless/autónomo): reintentar con confirm=True si aplica
            if isinstance(raw_out, dict) and raw_out.get("status") == "requires_confirmation":
                retry_args = dict(raw_out.get("args") or args)
                retry_args["confirm"] = True
                _, retry_content, retry_exc = ToolExecutor.execute_single_tool(
                    tc={"name": tool_name, "args": retry_args, "id": f"{tool_call_id}_c"},
                    llm_service=llm_service,
                    terminal_ui=terminal_ui,
                    delegation_context=None,
                )
                return self._stringify_result(retry_content), retry_exc is not None

        return self._stringify_result(result_content), exc is not None

    @staticmethod
    def _stringify_result(result: Any) -> str:
        if isinstance(result, str):
            return result
        if isinstance(result, (dict, list)):
            try:
                return json.dumps(result, ensure_ascii=False)
            except Exception:
                return str(result)
        return "" if result is None else str(result)

    def _build_asgi_app(self) -> ASGIApp:
        mcp_server = MCPServer(
            BRIDGE_SERVER_NAME,
            instructions=(
                "Servidor MCP interno de KogniTerm. Expone las herramientas nativas "
                "integradas con la TUI (diffs, terminal PTY en vivo, memoria y SuperAgent)."
            ),
        )

        @mcp_server.list_tools()
        async def _handle_list_tools() -> List[mcp_types.Tool]:
            return await asyncio.to_thread(self._list_tools_sync)

        @mcp_server.call_tool()
        async def _handle_call_tool(
            name: str, arguments: Optional[Dict[str, Any]]
        ) -> List[mcp_types.TextContent]:
            ctx = self._resolve_context()
            text, is_error = await asyncio.to_thread(
                self._execute_tool_sync, name, arguments or {}, ctx
            )
            if is_error and not text.startswith("Error"):
                text = f"Error: {text}"
            return [mcp_types.TextContent(type="text", text=text)]

        session_manager = StreamableHTTPSessionManager(
            app=mcp_server,
            json_response=True,
            stateless=True,
        )

        @contextlib.asynccontextmanager
        async def lifespan(_app: Starlette):
            async with session_manager.run():
                yield

        starlette_app = Starlette(lifespan=lifespan)

        async def _mcp_dispatch(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] == "lifespan":
                await starlette_app(scope, receive, send)
                return
            if scope["type"] == "http" and scope.get("path") in ("/mcp", "/mcp/"):
                await session_manager.handle_request(scope, receive, send)
                return
            resp = JSONResponse({"error": "Not Found"}, status_code=404)
            await resp(scope, receive, send)

        return _BearerAndThreadMiddleware(
            _mcp_dispatch,
            token=self._token,
            thread_var=self._current_thread_var,
        )

    async def ensure_started(self, startup_timeout: float = 5.0) -> str:
        """Asegura que el servidor MCP HTTP local esté escuchando y devuelve su URL."""
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()

        async with self._start_lock:
            if self.is_running:
                return self.base_url

            port = _find_free_port()
            asgi_app = self._build_asgi_app()
            config = uvicorn.Config(
                asgi_app,
                host="127.0.0.1",
                port=port,
                log_level="error",
                access_log=False,
            )
            server = uvicorn.Server(config)
            # Evitar que uvicorn instale manejadores de señal que interfieran con la TUI/CLI
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

            task = asyncio.create_task(server.serve(), name="kogniterm-mcp-bridge-uvicorn")
            self._port = port
            self._uvicorn_server = server
            self._server_task = task

            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if server.started:
                    logger.info(
                        "KogniTermMCPBridgeServer iniciado en http://127.0.0.1:%d/mcp",
                        port,
                    )
                    return self.base_url
                if task.done():
                    exc = task.exception() if not task.cancelled() else None
                    self._port = None
                    raise RuntimeError(
                        f"KogniTermMCPBridgeServer falló al iniciar: {exc}"
                    )
                await asyncio.sleep(0.02)

            raise RuntimeError(
                f"KogniTermMCPBridgeServer no estuvo listo en {startup_timeout}s"
            )

    async def astop(self) -> None:
        """Detiene ordenadamente el servidor MCP HTTP local."""
        srv = self._uvicorn_server
        task = self._server_task
        self._uvicorn_server = None
        self._server_task = None
        self._port = None
        if srv is not None:
            srv.should_exit = True
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                task.cancel()

    def stop_sync(self) -> None:
        srv = self._uvicorn_server
        if srv is not None:
            srv.should_exit = True
        self._uvicorn_server = None
        self._server_task = None
        self._port = None


_DEFAULT_BRIDGE: Optional[KogniTermMCPBridgeServer] = None


def get_kogniterm_mcp_bridge() -> KogniTermMCPBridgeServer:
    """Devuelve la instancia singleton del servidor MCP puente de KogniTerm."""
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None:
        _DEFAULT_BRIDGE = KogniTermMCPBridgeServer()
    return _DEFAULT_BRIDGE
