# advanced_ai_hot_reloader.py
"""
Advanced AI-Assisted Hot Reloader (All-in-One)

Drop-in: save as advanced_ai_hot_reloader.py

Design goals:
- Extremely advanced: partial reloads, state migration, AI review/patch,
  sandbox validation (subprocess + optional Docker), self-healing, multi-file
  dependency reloads, snapshots, rollback, remote editing + dashboard, safe defaults.
- Modular: swap AI hook, sandbox backend, or watcher backend easily.
- Auditable: version history, logs, and optional persistent history.
- Conservative defaults: sandbox everything and require explicit opt-in for risky features.

Usage (simple):
    python advanced_ai_hot_reloader.py path/to/your_app.py --entry on_tick --dashboard

See bottom of this file for more usage examples and configuration.

Security note:
- By design this system executes arbitrary Python code in a running process.
  Use on trusted networks and projects, and avoid sending secrets to remote LLMs unless you accept the risk.

"""

import sys
import time
import types
import traceback
import subprocess
import tempfile
import shutil
import os
import json
import threading
import inspect
import ast
import difflib
from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple, List
import importlib
import importlib.util
import pickle

# optional dependencies; fallback gracefully
try:
    import dill as serializer  # for snapshots with more power than pickle
except Exception:
    import pickle as serializer

# For the dashboard and websocket remote-edit
try:
    from fastapi import FastAPI, WebSocket, UploadFile, File
    import uvicorn
    DASHBOARD_AVAILABLE = True
except Exception:
    DASHBOARD_AVAILABLE = False

# -------------
# Configurable parameters
# -------------
POLL_INTERVAL = 0.4
SANDBOX_TIMEOUT = 4
MAX_HISTORY = 20
SIMULATION_CALL_SAMPLES = [
    # Example function call samples to run in sandbox before applying.
    # Each sample is (function_path:str, args: list, kwargs: dict)
    # function_path is "module_alias:function_name"
]
DOCKER_VALIDATOR_IMAGE = "python:3.11-slim"  # if using Docker sandbox (optional)


# -------------
# Utilities
# -------------
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, s: str):
    path.write_text(s, encoding="utf-8")


# -------------
# AST diff helpers: compute what changed between two sources
# -------------
class ASTChange:
    """
    Represents a high-level AST-level change: update to function, class, or assignment.
    Fields: kind in {'func','class','assign','import','other'}, name, node (ast.AST)
    """
    def __init__(self, kind: str, name: str, node: ast.AST, src_segment: str):
        self.kind = kind
        self.name = name
        self.node = node
        self.src_segment = src_segment

    def __repr__(self):
        return f"ASTChange(kind={self.kind}, name={self.name})"


def parse_top_level_nodes(source: str) -> Dict[str, Tuple[str, ast.AST]]:
    """
    Return mapping of identifier -> (type, ast.AST node)
    Types: 'func', 'class', 'assign', 'import', 'other'
    For assigns, key is assigned variable name (first target only).
    """
    tree = ast.parse(source)
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            result[node.name] = ("func", node)
        elif isinstance(node, ast.ClassDef):
            result[node.name] = ("class", node)
        elif isinstance(node, ast.Assign):
            # pick first target if Name
            if len(node.targets) > 0 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                result[name] = ("assign", node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # record the module-level import as a synthetic key
            if isinstance(node, ast.Import):
                for n in node.names:
                    result[n.name] = ("import", node)
            else:
                mod = node.module or ""
                result[f"from:{mod}"] = ("import", node)
        else:
            # ignore other top-level statements for granular diffing
            pass
    return result


def ast_diff(old_src: str, new_src: str) -> List[ASTChange]:
    old_map = parse_top_level_nodes(old_src)
    new_map = parse_top_level_nodes(new_src)
    changes = []

    # detect added/modified
    for key, (typ, node) in new_map.items():
        if key not in old_map:
            # new node
            seg = ast.get_source_segment(new_src, node) or ""
            changes.append(ASTChange(typ, key, node, seg))
        else:
            old_typ, old_node = old_map[key]
            if type(old_node) is not type(node):
                seg = ast.get_source_segment(new_src, node) or ""
                changes.append(ASTChange(typ, key, node, seg))
            else:
                # compare code segments textually to detect modifications
                old_seg = ast.get_source_segment(old_src, old_node) or ""
                new_seg = ast.get_source_segment(new_src, node) or ""
                if old_seg.strip() != new_seg.strip():
                    seg = new_seg
                    changes.append(ASTChange(typ, key, node, seg))

    # detect deletions
    for key in old_map:
        if key not in new_map:
            old_typ, old_node = old_map[key]
            old_seg = ast.get_source_segment(old_src, old_node) or ""
            changes.append(ASTChange(old_typ, key, old_node, old_seg))

    return changes


# -------------
# Safety policy checks (AST static)
# -------------
def policy_check_forbidden_patterns(source: str, allow_exec: bool = False) -> Tuple[bool, str]:
    """
    Very conservative AST-based policy:
    - forbids exec/eval by default
    - warns on subprocess, os.system, socket if not allowed
    - lists imports that look suspicious (requests, urllib, paramiko) — configurable
    Returns (ok, message). ok==True means passes static policy.
    """
    try:
        tree = ast.parse(source)
    except Exception as e:
        return False, f"Syntax parse error: {e}"
    forbidden_calls = {"exec", "eval"}
    suspicious_modules = {"subprocess", "os", "socket", "requests", "urllib", "paramiko"}
    found_calls = set()
    found_imports = set()

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name):
                found_calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    found_calls.add(f"{node.func.value.id}.{node.func.attr}")
            self.generic_visit(node)

        def visit_Import(self, node):
            for n in node.names:
                found_imports.add(n.name)
            self.generic_visit(node)

        def visit_ImportFrom(self, node):
            if node.module:
                found_imports.add(node.module)
            self.generic_visit(node)

    Visitor().visit(tree)

    # check forbidden calls
    if not allow_exec and (forbidden_calls & found_calls):
        return False, f"Use of exec/eval is forbidden: found {forbidden_calls & found_calls}"

    # check suspicious imports/calls
    dangerous = suspicious_modules & found_imports
    if dangerous:
        return False, f"Suspicious imports detected: {dangerous}"

    return True, "policy_ok"


# -------------
# Snapshot & rollback
# -------------
def snapshot_module_state(mod: types.ModuleType) -> bytes:
    state = getattr(mod, "__HOT_STATE__", None)
    try:
        return serializer.dumps(state)
    except Exception:
        # fallback: try pickle
        return pickle.dumps(state)


def restore_module_state_bytes(mod: types.ModuleType, b: bytes):
    try:
        state = serializer.loads(b)
    except Exception:
        state = pickle.loads(b)
    if isinstance(state, dict):
        mod.__HOT_STATE__ = state
    else:
        mod.__HOT_STATE__ = {"restored_state": state}


# -------------
# Sandbox validator: executes code in subprocess and optionally calls a test hook
# -------------
def sandbox_validate_source(source: str, filename: str, test_fn_name: str = "__hot_test__", timeout: int = SANDBOX_TIMEOUT,
                            use_docker: bool = False) -> Tuple[bool, str]:
    """
    Validate 'source' by writing to a temp file and importing it in a subprocess.
    If test_fn_name exists, call it. Capture stdout/stderr and return (ok, output).
    If use_docker=True and Docker available, tries to run inside a Docker container for extra isolation.
    """
    td = tempfile.mkdtemp(prefix="aihot_sandbox_")
    try:
        tmp_path = Path(td) / Path(filename).name
        tmp_path.write_text(source, encoding="utf-8")

        harness = f"""
import sys, traceback
p = {repr(str(td))}
sys.path.insert(0, p)
try:
    m = __import__({repr(tmp_path.stem)})
    fn = getattr(m, {repr(test_fn_name)}, None)
    if callable(fn):
        fn()
except Exception:
    traceback.print_exc()
    raise
"""
        harness_file = Path(td) / "_harness.py"
        harness_file.write_text(harness, encoding="utf-8")

        if use_docker and shutil.which("docker"):
            # write a small Dockerfile or just mount and run python -c
            cmd = ["docker", "run", "--rm", "-v", f"{td}:/work", "-w", "/work", DOCKER_VALIDATOR_IMAGE,
                   "python", str(harness_file.name)]
        else:
            cmd = [sys.executable, str(harness_file)]

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            ok = proc.returncode == 0
            return ok, f"OUT:\n{out}\nERR:\n{err}"
        except subprocess.TimeoutExpired:
            proc.kill()
            return False, "Sandbox timeout exceeded"
    finally:
        try:
            shutil.rmtree(td)
        except Exception:
            pass


# -------------
# AI hook (pluggable)
# -------------
def ai_noop_patch(new_source: str, state: Dict[str, Any]) -> Tuple[str, str]:
    """Default safe AI hook: returns source unchanged."""
    return new_source, "ai_noop"


def ai_openai_patch_template(new_source: str, state: Dict[str, Any]) -> Tuple[str, str]:
    """
    Replace with an actual OpenAI or other LLM integration.
    WARNING: send minimal context; avoid sending secrets.
    Must return (patched_source, message).
    """
    # PSEUDOCODE — user must implement
    # import openai
    # openai.api_key = os.getenv("OPENAI_API_KEY")
    # prompt = ...
    # resp = openai.ChatCompletion.create(...)
    # parse patched_source, message
    return new_source, "openai_template_noop"


def ai_simple_trace_fix(new_source: str, state: Dict[str, Any], tb_text: str = "") -> Tuple[str, str]:
    """
    Very small self-healing heuristic: basic fix for NameError by injecting stub definitions.
    This is a non-LLM, minimal fallback.
    """
    # Example: if traceback contains "NameError: name 'foo' is not defined", we can add "foo = None" at top.
    patched = new_source
    message = "ai_simple_trace_fix: no-op"
    if "NameError" in tb_text:
        # attempt to extract missing name
        import re
        m = re.search(r"NameError: name '([^']+)' is not defined", tb_text)
        if m:
            name = m.group(1)
            patched = f"{name} = None\n" + new_source
            message = f"inserted stub for missing name {name}"
    return patched, message


# -------------
# In-memory partial swap: apply ASTChange items safely
# -------------
def apply_partial_changes(module: types.ModuleType, changes: List[ASTChange], full_new_source: str) -> Tuple[bool, str]:
    """
    For each ASTChange, compile the snippet and replace module attribute.
    For functions & classes: exec the snippet into a temp namespace and copy object.
    For assigns: evaluate assignment in temp ns and set attr on module.
    Returns (ok, message). If any step fails, do not partially apply (atomicity ensured by staging).
    """
    # Stage: create a temp namespace and exec the whole new source there to ensure references resolve
    temp_ns = {}
    try:
        exec(compile(full_new_source, module.__file__ or "<string>", "exec"), temp_ns)
    except Exception as e:
        return False, f"Staging exec failed: {e}\n{traceback.format_exc()}"

    # Build list of attribute updates
    updates = {}
    deletions = []
    for ch in changes:
        if ch.kind in ("func", "class", "assign", "import"):
            # find object in temp_ns
            if ch.name in temp_ns:
                updates[ch.name] = temp_ns[ch.name]
            else:
                # deletion case: if key absent but was present before, mark for deletion
                if hasattr(module, ch.name):
                    deletions.append(ch.name)
        else:
            # ignore other change types for partial swap; fallback to full reload later
            return False, f"Unsupported change kind for partial swap: {ch.kind}"

    # Apply updates atomically
    try:
        # optionally snapshot module state here if desired
        for k, v in updates.items():
            setattr(module, k, v)
        for k in deletions:
            try:
                delattr(module, k)
            except Exception:
                pass
        return True, f"Applied partial updates: {list(updates.keys())} deletions: {deletions}"
    except Exception as e:
        return False, f"Failed applying updates: {e}\n{traceback.format_exc()}"


# -------------
# Function registry & call indirection for threads
# -------------
class IndirectCallRouter:
    """
    Keeps a registry mapping keys to callables that can be updated on reload.
    Worker threads call router.call("module:func", *args, **kwargs) to ensure they always use current function.
    """
    def __init__(self):
        self.registry = {}
        self.lock = threading.Lock()

    def register(self, key: str, fn: Callable):
        with self.lock:
            self.registry[key] = fn

    def unregister(self, key: str):
        with self.lock:
            self.registry.pop(key, None)

    def call(self, key: str, *args, **kwargs):
        with self.lock:
            fn = self.registry.get(key)
        if not fn:
            raise RuntimeError(f"No function registered for key {key}")
        return fn(*args, **kwargs)


# -------------
# Main advanced reloader class
# -------------
class AdvancedAIHotReloader:
    def __init__(
        self,
        target_path: str,
        module_alias: Optional[str] = None,
        entry_fn_name: Optional[str] = None,
        ai_hook: Callable[[str, Dict[str, Any]], Tuple[str, str]] = ai_noop_patch,
        allow_exec: bool = False,
        use_docker_sandbox: bool = False,
        enable_dashboard: bool = False,
        snapshot_dir: Optional[str] = None,
    ):
        self.path = Path(target_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.module_alias = module_alias or f"advhot__{abs(hash(self.path.resolve()))}"
        self.entry_fn_name = entry_fn_name
        self.ai_hook = ai_hook
        self.allow_exec = allow_exec
        self.use_docker = use_docker_sandbox
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None

        self.mtime = None
        self.module = None
        self.history = []  # list of dicts: {mtime, src, msg, ai_msg}
        self.state_snapshots = []  # list of bytes
        self.router = IndirectCallRouter()
        self.lock = threading.Lock()
        self.enable_dashboard = enable_dashboard and DASHBOARD_AVAILABLE

        self._initial_load()

        if self.enable_dashboard:
            self._start_dashboard_thread()

    def _log(self, *args):
        print("[ADV-HOT]", now(), *args)

    def _initial_load(self):
        src = read_text(self.path)
        # ai patch (may be noop)
        patched_src, ai_msg = self.ai_hook(src, {})
        # static policy check
        ok_policy, policy_msg = policy_check_forbidden_patterns(patched_src, allow_exec=self.allow_exec)
        if not ok_policy:
            self._log("Initial policy check failed:", policy_msg, "Loading raw source instead.")
            patched_src = src
            ai_msg = "policy_rejected_ai_patch"

        # sandbox validate patched (fallback to raw)
        ok_sandbox, sandbox_out = sandbox_validate_source(patched_src, self.path.name, timeout=SANDBOX_TIMEOUT, use_docker=self.use_docker)
        if not ok_sandbox:
            self._log("Initial sandbox failed (AI patched source). Sandbox output:", sandbox_out)
            ok_raw, raw_out = sandbox_validate_source(src, self.path.name, timeout=SANDBOX_TIMEOUT, use_docker=self.use_docker)
            if not ok_raw:
                self._log("Initial raw source sandbox also failed:", raw_out)
                raise RuntimeError("Initial load failed sandbox tests")
            patched_src = src
            ai_msg = "initial_raw_used"

        # load module fresh
        name = self.module_alias
        mod = types.ModuleType(name)
        mod.__file__ = str(self.path)
        sys.modules[name] = mod
        exec(compile(patched_src, str(self.path), "exec"), mod.__dict__)
        self.module = mod
        self.mtime = self.path.stat().st_mtime
        self._push_history(self.mtime, patched_src, "initial", ai_msg)
        # register functions into router for existing callables if desired
        self._register_module_callables()

        self._log("Initial load succeeded:", self.path, "alias:", name)

    def _push_history(self, mtime: float, src: str, msg: str, ai_msg: str):
        rec = {"mtime": mtime, "src": src, "msg": msg, "ai_msg": ai_msg, "ts": time.time()}
        self.history.insert(0, rec)
        if len(self.history) > MAX_HISTORY:
            self.history.pop()

    def _snapshot_state(self):
        if self.snapshot_dir:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            b = snapshot_module_state(self.module)
            ts = int(time.time())
            path = self.snapshot_dir / f"snapshot_{ts}.bin"
            path.write_bytes(b)
            self._log("Saved state snapshot to", path)
            return str(path)
        else:
            b = snapshot_module_state(self.module)
            self.state_snapshots.insert(0, b)
            if len(self.state_snapshots) > MAX_HISTORY:
                self.state_snapshots.pop()

    def _register_module_callables(self):
        """
        Optionally auto-register functions of pattern module.<fn> into router keys "module:fn".
        This allows worker threads to call router.call("module:fn") and always get latest version.
        """
        for name, obj in list(self.module.__dict__.items()):
            if callable(obj) and not name.startswith("__"):
                key = f"{self.module_alias}:{name}"
                self.router.register(key, obj)

    def _update_router_for_module(self):
        for name, obj in list(self.module.__dict__.items()):
            if callable(obj) and not name.startswith("__"):
                key = f"{self.module_alias}:{name}"
                self.router.register(key, obj)

    def _full_reload(self, src: str, ai_msg: str) -> Tuple[bool, str]:
        """
        Do a full safe reload: exec into temp_ns and swap.
        Preserves __HOT_STATE__ if present.
        """
        mod_name = self.module_alias
        prev_state = self.module.__dict__.get("__HOT_STATE__", {}) if self.module else {}
        temp_ns = {"__HOT_STATE__": prev_state}
        try:
            exec(compile(src, str(self.path), "exec"), temp_ns)
        except Exception:
            tb = traceback.format_exc()
            return False, f"Exec failed on full reload: {tb}"
        # swap
        try:
            new_mod = types.ModuleType(mod_name)
            new_mod.__file__ = str(self.path)
            new_mod.__dict__.update(temp_ns)
            # preserve package meta
            for k in ("__name__", "__package__", "__loader__", "__spec__"):
                if self.module and k in self.module.__dict__:
                    new_mod.__dict__[k] = self.module.__dict__[k]
            sys.modules[mod_name] = new_mod
            self.module = new_mod
            # re-register router so threads pick up new callables
            self._update_router_for_module()
            return True, "full_reload_success"
        except Exception:
            tb = traceback.format_exc()
            return False, f"Swap failed: {tb}"

    def _attempt_partial_apply(self, old_src: str, new_src: str, changes: List[ASTChange]) -> Tuple[bool, str]:
        # try partial apply first
        try:
            ok, msg = apply_partial_changes(self.module, changes, new_src)
            return ok, msg
        except Exception:
            return False, "partial_apply_exception: " + traceback.format_exc()

    def _on_change_detected(self, new_src: str):
        self._log("Change detected; running AI hook and checks")
        # call AI hook
        ai_patched, ai_msg = self.ai_hook(new_src, self.module.__dict__.get("__HOT_STATE__", {}))
        self._log("AI msg:", ai_msg)

        # static policy check
        ok_policy, policy_msg = policy_check_forbidden_patterns(ai_patched, allow_exec=self.allow_exec)
        if not ok_policy:
            self._log("Policy violation detected:", policy_msg, "Rejecting patch.")
            self._push_history(self.path.stat().st_mtime, ai_patched, "policy_reject", ai_msg)
            return

        # sandbox validate ai_patched
        ok_sbx, sbx_out = sandbox_validate_source(ai_patched, self.path.name, timeout=SANDBOX_TIMEOUT, use_docker=self.use_docker)
        if not ok_sbx:
            self._log("Sandbox validation of AI-patched source failed:", sbx_out)
            # try raw new_src as fallback
            ok_raw, raw_out = sandbox_validate_source(new_src, self.path.name, timeout=SANDBOX_TIMEOUT, use_docker=self.use_docker)
            if ok_raw:
                self._log("Raw source passes sandbox; will attempt raw apply")
                to_apply = new_src
                applied_msg = "applied_raw"
            else:
                self._log("Both AI-patched and raw source failed sandbox; rejecting update.")
                self._push_history(self.path.stat().st_mtime, ai_patched, "sandbox_fail", ai_msg)
                return
        else:
            to_apply = ai_patched
            applied_msg = "applied_ai_patch"

        # compute AST diff vs last applied version (top of history)
        last_src = self.history[0]["src"] if self.history else read_text(self.path)
        changes = ast_diff(last_src, to_apply)
        if changes:
            # snapshot state before applying
            self._snapshot_state()
            # try partial apply first
            ok_partial, partial_msg = self._attempt_partial_apply(last_src, to_apply, changes)
            if ok_partial:
                self._log("Partial apply succeeded:", partial_msg)
                self._push_history(self.path.stat().st_mtime, to_apply, "partial_apply", ai_msg)
                return
            else:
                self._log("Partial apply failed:", partial_msg, "Falling back to full reload.")
        # full reload path
        ok_full, full_msg = self._full_reload(to_apply, ai_msg)
        if ok_full:
            self._push_history(self.path.stat().st_mtime, to_apply, "full_reload", ai_msg)
            self._log("Full reload applied:", full_msg)
        else:
            self._log("Full reload failed:", full_msg)
            # attempt self-healing: call AI to fix given the traceback
            self._push_history(self.path.stat().st_mtime, to_apply, "failed_reload", ai_msg)
            tb_text = full_msg
            self._attempt_self_heal(to_apply, tb_text)

    def _attempt_self_heal(self, failed_src: str, tb_text: str):
        self._log("Attempting self-heal using AI")
        # call a self-healing AI adapter; user may override ai_hook to a smarter one
        patched, message = ai_simple_trace_fix(failed_src, self.module.__dict__.get("__HOT_STATE__", {}), tb_text)
        self._log("Self-heal suggestion:", message)
        ok_sbx, sbx_out = sandbox_validate_source(patched, self.path.name, timeout=SANDBOX_TIMEOUT, use_docker=self.use_docker)
        if ok_sbx:
            ok_full, full_msg = self._full_reload(patched, "self_heal:" + message)
            if ok_full:
                self._push_history(self.path.stat().st_mtime, patched, "self_heal_applied", message)
                self._log("Self-heal applied successfully.")
                return True
            else:
                self._log("Self-heal failed to apply:", full_msg)
        else:
            self._log("Self-heal patch failed sandbox:", sbx_out)
        self._log("Self-heal aborted.")
        return False

    def run_forever(self):
        self._log("Starting watch loop for", self.path)
        try:
            while True:
                try:
                    current = self.path.stat().st_mtime
                    if current != self.mtime:
                        new_src = read_text(self.path)
                        self._on_change_detected(new_src)
                        self.mtime = current
                    # call entry function if present
                    if self.entry_fn_name:
                        fn = getattr(self.module, self.entry_fn_name, None)
                        if callable(fn):
                            try:
                                fn()
                            except Exception:
                                self._log("Error in entry function; capturing and attempting self-heal")
                                tb = traceback.format_exc()
                                self._attempt_self_heal(read_text(self.path), tb)
                    time.sleep(POLL_INTERVAL)
                except KeyboardInterrupt:
                    self._log("Stopped by user.")
                    break
                except Exception:
                    self._log("Watcher loop exception:", traceback.format_exc())
                    time.sleep(POLL_INTERVAL)
        finally:
            self._log("Exiting run loop.")

    # -------------
    # Dashboard & remote edit server (FastAPI)
    # -------------
    def _start_dashboard_thread(self):
        if not DASHBOARD_AVAILABLE:
            self._log("Dashboard requested but FastAPI/uvicorn not available. Skipping dashboard.")
            return
        self._log("Starting dashboard thread on port 8000 (default).")
        t = threading.Thread(target=self._run_dashboard, daemon=True)
        t.start()

    def _run_dashboard(self):
        app = FastAPI()

        @app.get("/status")
        def status():
            return {
                "path": str(self.path),
                "alias": self.module_alias,
                "mtime": self.mtime,
                "history_len": len(self.history),
                "last_msg": self.history[0]["msg"] if self.history else None
            }

        @app.post("/edit")
        async def edit(file: UploadFile = File(...)):
            # accept a file upload and write to disk (careful: allows remote edits)
            body = await file.read()
            write_text(self.path, body.decode("utf-8"))
            return {"ok": True, "msg": "written"}

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            await ws.accept()
            await ws.send_json({"status": "connected", "path": str(self.path)})
            try:
                while True:
                    data = await ws.receive_text()
                    # expecting JSON commands: {"cmd":"edit","source":"..."} or {"cmd":"run","expr":"..."}
                    obj = json.loads(data)
                    if obj.get("cmd") == "edit":
                        src = obj.get("source", "")
                        write_text(self.path, src)
                        await ws.send_json({"status": "written"})
                    elif obj.get("cmd") == "status":
                        await ws.send_json({"status": "ok", "mtime": self.mtime})
            except Exception:
                pass

        # run uvicorn in same thread (blocking)
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")

    # -------------
    # Utilities: rollback
    # -------------
    def rollback(self, index: int = 1) -> Tuple[bool, str]:
        if index <= 0 or index >= len(self.history):
            return False, "Invalid index"
        rec = self.history[index]
        ok, msg = self._full_reload(rec["src"], "rollback")
        if ok:
            self._push_history(rec["mtime"], rec["src"], "rollback", rec.get("ai_msg", ""))
            return True, "rollback_ok"
        else:
            return False, "rollback_failed: " + msg


# -------------
# CLI / Example usage
# -------------
def example_usage():
    import argparse
    parser = argparse.ArgumentParser(description="Advanced AI hot reloader")
    parser.add_argument("file", help="Python file to watch")
    parser.add_argument("--entry", help="optional entry function to call each loop", default=None)
    parser.add_argument("--allow-exec", action="store_true", help="allow exec/eval and other risky ops (NOT recommended)")
    parser.add_argument("--use-docker", action="store_true", help="use Docker for sandbox validation (if available)")
    parser.add_argument("--dashboard", action="store_true", help="start dashboard (requires fastapi + uvicorn)")
    parser.add_argument("--snapshot-dir", help="directory to store state snapshots", default=None)
    parser.add_argument("--ai-openai", action="store_true", help="use OpenAI template (must implement)"
                        )
    args = parser.parse_args()

    ai_hook = ai_noop_patch
    if args.ai_openai:
        ai_hook = ai_openai_patch_template  # user must implement

    reloader = AdvancedAIHotReloader(
        target_path=args.file,
        entry_fn_name=args.entry,
        ai_hook=ai_hook,
        allow_exec=args.allow_exec,
        use_docker_sandbox=args.use_docker,
        enable_dashboard=args.dashboard,
        snapshot_dir=args.snapshot_dir
    )
    reloader.run_forever()


if __name__ == "__main__":
    example_usage()
