"""Run-scoped file storage behind the deep agent's file tools.

Every agent in a run sees one file tree. Two backends implement it:

- ``conductor`` (default): Conductor's file API. Each write uploads a new
  immutable file owned by the writing agent's execution, with the logical path
  in the file name. A path resolves to its newest version, so the last writer
  wins. The server lists only the files one workflow owns, so the backend lists
  the caller, its ancestors and its descendants, and merges them. A parent sees
  its sub-agents' files and a sub-agent sees its parent's. Sibling sub-agents do
  not see each other's files. Needs ``conductor.file-storage.enabled=true`` and
  the ``GET /api/files/{workflowId}/search`` listing.
- ``local``: a directory per run on the worker's disk. For development only:
  workers on different machines do not share it.

Paths: ``/a/b.md`` is run-global. A relative path resolves to the calling
agent's home directory: the root for the top-level agent, and
``subagents/<name>-<id>`` for a sub-agent. A sub-agent may write only inside
its home directory; it may read any path it can see.

Run files: every uploaded file that a workflow of the run owns is a run file,
whatever produced it. A file written with the workspace tools keeps its path.
A file from anything else, such as an image, audio or PDF that a server AI task
generated, or a file a worker uploaded, is listed at
``/generated/<task reference name>/<file name>`` (``/generated/<file name>``
when no task produced it), with its content type and handle. The agent sees
these files with ``ls``; ``read_file`` gives the content type, size and handle
of a file that is not text.

Getting files out of a run (pass the root execution id)::

    files = list_run_files(execution_id)          # {path: FileEntry}
    export_run(execution_id, "out")                # every file, at its path
    export_run(execution_id, "out", types=["image/*", "audio/*"])
    export_report(execution_id, "/report.md")      # report.pdf, .html, .md

``export_report`` converts a workspace markdown file with the server's
``CONVERT_DOCUMENT`` task, without an LLM call, and embeds images that point
at run files. The results are run files too (``/report.pdf``).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import posixpath
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, unquote

from conductor.ai.agents.tool import ToolContext

STORAGE_ENV = "CONDUCTOR_DEEP_AGENT_STORAGE"

# Files per list request. The server allows at most 5000.
LIST_PAGE_SIZE = 1000
"""Selects the backend: ``conductor`` (default) or ``local``."""

SUBAGENTS_ENV = "CONDUCTOR_DEEP_AGENT_SUBAGENTS"
"""JSON list of sub-agent names, set by ``deep_agent()``.

Tool workers run in separate processes, so configuration travels through the
environment rather than a closure.
"""

WORKSPACE_ENV = "CONDUCTOR_DEEP_AGENT_WORKSPACE"
"""Root directory for the ``local`` backend."""

DEFAULT_WORKSPACE = "./workspace"

TEXT_CONTENT_TYPE = "text/plain; charset=utf-8"
"""Content type of files written with the workspace tools."""


@dataclass
class FileEntry:
    """The newest version of one logical path."""

    path: str
    size: int
    owner: str = ""
    task_id: str = ""
    created_at: int = 0
    handle: Optional[str] = None
    content_type: str = ""
    task_ref: str = ""
    """Reference name of the task that produced the file, when known."""


# ── paths ────────────────────────────────────────────────────────────────


def normalize(path: str) -> str:
    """Normalize a path to ``a/b.md`` form, refusing escapes from the run tree."""
    raw = (path or "").strip().lstrip("/")
    if not raw:
        return ""
    rel = posixpath.normpath(raw)
    if rel == ".":
        return ""
    if rel == ".." or rel.startswith("../"):
        raise ValueError(f"path {path!r} is outside the workspace")
    return rel


def subagent_names() -> List[str]:
    try:
        names = json.loads(os.environ.get(SUBAGENTS_ENV) or "[]")
    except ValueError:
        return []
    return [n for n in names if isinstance(n, str)]


def home_of(context: Optional[ToolContext]) -> str:
    """The calling agent's home directory: ``""`` for the top-level agent."""
    if context is None or context.agent_name not in subagent_names():
        return ""
    return f"subagents/{context.agent_name}-{(context.execution_id or 'local')[:8]}"


def resolve(context: Optional[ToolContext], path: str) -> str:
    """Resolve a tool path: absolute paths are run-global, relative ones start at home."""
    if (path or "").strip().startswith("/"):
        return normalize(path)
    return normalize(posixpath.join(home_of(context), (path or "").strip()))


SUBAGENTS_DIR = "subagents"


def check_writable(context: Optional[ToolContext], path: str) -> None:
    """Refuse writes outside the caller's own area.

    A sub-agent writes only inside its home directory. Every other agent,
    including the top-level one, may write anywhere except another sub-agent's
    directory, so what a sub-agent produced stays as it wrote it. No agent
    writes under ``/generated``, so everything there was produced by a tool.
    """
    home = home_of(context)
    if not path:
        raise ValueError("path must name a file")
    if path == GENERATED_DIR or path.startswith(GENERATED_DIR + "/"):
        raise ValueError(
            f"/{GENERATED_DIR} holds files that tools generated and no agent can write "
            "there; write your file somewhere else"
        )
    if home:
        if path != home and not path.startswith(home + "/"):
            raise ValueError(
                f"a sub-agent may only write inside its own directory /{home}; "
                f"use a relative path such as {posixpath.basename(path)!r}"
            )
    elif path == SUBAGENTS_DIR or path.startswith(SUBAGENTS_DIR + "/"):
        raise ValueError(
            f"/{path} belongs to a sub-agent and only that sub-agent can change it; "
            "write your own file instead"
        )


# ── backends ─────────────────────────────────────────────────────────────


class _Backend:
    def list(self, context: Optional[ToolContext]) -> Dict[str, FileEntry]:
        raise NotImplementedError

    def read(self, context: Optional[ToolContext], entry: FileEntry) -> bytes:
        raise NotImplementedError

    def write(
        self,
        context: Optional[ToolContext],
        path: str,
        data: bytes,
        content_type: str = TEXT_CONTENT_TYPE,
    ) -> Tuple[FileEntry, Optional[str]]:
        """Store *data* at *path*. Returns the entry and the previous owner if it differs."""
        raise NotImplementedError

    def written_by_task(self, context: Optional[ToolContext], path: str) -> Optional[FileEntry]:
        """The version of *path* this tool call already wrote, if it is a retried delivery."""
        return None


class LocalBackend(_Backend):
    """One directory per run, keyed by the root execution id."""

    def _root(self, context: Optional[ToolContext]) -> Path:
        from conductor.ai.agents.deep import _run_id  # root-id lookup lives with the harness

        base = Path(os.environ.get(WORKSPACE_ENV) or DEFAULT_WORKSPACE)
        root = (base / _run_id(context)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def list(self, context):
        root = self._root(context)
        out = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                out[rel] = FileEntry(path=rel, size=p.stat().st_size)
        return out

    def read(self, context, entry):
        return (self._root(context) / entry.path).read_bytes()

    def write(self, context, path, data, content_type=TEXT_CONTENT_TYPE):
        target = self._root(context) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return FileEntry(path=path, size=len(data)), None


class ConductorBackend(_Backend):
    """Conductor's file API. Every write is a new version; the newest one wins.

    The server lists only the files one workflow owns, so the backend finds the
    caller's family (its ancestors and descendants) and lists each member.
    """

    def __init__(self):
        self._client = None
        self._workflow_client = None
        self._lock = threading.Lock()
        self._ancestors: Dict[str, List[str]] = {}
        self._task_refs: Dict[str, str] = {}

    def _files(self):
        with self._lock:
            if self._client is None:
                from conductor.client.configuration.configuration import Configuration
                from conductor.client.orkes_clients import OrkesClients

                self._client = OrkesClients(configuration=Configuration()).get_file_client()
            return self._client

    def _workflows(self):
        with self._lock:
            if self._workflow_client is None:
                from conductor.client.configuration.configuration import Configuration
                from conductor.client.orkes_clients import OrkesClients

                self._workflow_client = OrkesClients(
                    configuration=Configuration()
                ).get_workflow_client()
            return self._workflow_client

    def _execution(self, context: Optional[ToolContext]) -> str:
        if context is None or not context.execution_id:
            raise ValueError("the conductor file backend needs a running execution")
        return context.execution_id

    def family(self, execution: str) -> List[str]:
        """*execution*, its ancestors and its descendants.

        A parent sees its sub-agents' files and a sub-agent sees its parent's.
        Siblings are not in each other's family. Ancestors do not change, so they
        are cached. Descendants are read again on each call, because a running
        agent starts new sub-agents.
        """
        workflows = self._workflows()
        out: List[str] = []
        seen = set()
        queue = [execution]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            out.append(current)
            wf = workflows.get_workflow(current, include_tasks=True)
            if current == execution and current not in self._ancestors:
                self._ancestors[current] = self._parents(wf)
            for task in getattr(wf, "tasks", None) or []:
                self._remember_ref(task)
                child = getattr(task, "sub_workflow_id", None)
                if child:
                    queue.append(child)
        out.extend(a for a in self._ancestors.get(execution, []) if a not in seen)
        return out

    def _remember_ref(self, task: Any) -> None:
        task_id = getattr(task, "task_id", None)
        ref = getattr(task, "reference_task_name", None)
        if task_id and ref:
            self._task_refs[task_id] = ref

    def _task_ref(self, item: Any) -> str:
        """Reference name of the task that uploaded *item*, or ``""``."""
        task_id = item.task_id or ""
        if not task_id:
            return ""
        if task_id not in self._task_refs and item.workflow_id:
            # An ancestor's task, or one that started after family() read the tasks.
            wf = self._workflows().get_workflow(item.workflow_id, include_tasks=True)
            for task in getattr(wf, "tasks", None) or []:
                self._remember_ref(task)
        return self._task_refs.get(task_id, "")

    def _parents(self, wf: Any) -> List[str]:
        parents: List[str] = []
        parent = getattr(wf, "parent_workflow_id", None)
        while parent and parent not in parents:
            parents.append(parent)
            parent = getattr(
                self._workflows().get_workflow(parent, include_tasks=False),
                "parent_workflow_id",
                None,
            )
        return parents

    def owned(self, execution: str) -> List[Any]:
        """Every uploaded version that *execution* owns, oldest first."""
        return [
            item
            for item in self._files().iter_files(execution, page_size=LIST_PAGE_SIZE)
            if (item.upload_status or UPLOADED) == UPLOADED
        ]

    def versions(self, context: Optional[ToolContext]) -> List[Any]:
        """Every uploaded version visible to the caller, oldest first."""
        items: List[Any] = []
        for execution in self.family(self._execution(context)):
            items.extend(self.owned(execution))
        items.sort(key=lambda f: f.created_at or 0)
        return items

    def list(self, context):
        out: Dict[str, FileEntry] = {}
        for item in self.versions(context):
            path = workspace_path(item)
            ref = self._task_ref(item)
            if path is None:
                name = posixpath.basename(unquote(item.file_name or "")) or item.file_handle_id
                path = posixpath.join(GENERATED_DIR, ref, name) if ref else posixpath.join(
                    GENERATED_DIR, name
                )
            out[path] = _entry(path, item, ref)  # oldest first, so the newest version wins
        return out

    def read(self, context, entry):
        # The owner can always download its own file.
        owner = entry.owner or self._execution(context)
        return self._files().download_bytes(owner, entry.handle)

    def written_by_task(self, context, path):
        task_id = context.task_id if context else ""
        if not task_id:
            return None
        for item in self.owned(self._execution(context)):
            if workspace_path(item) == path and item.task_id == task_id:
                return _entry(path, item)
        return None

    def write(self, context, path, data, content_type=TEXT_CONTENT_TYPE):
        from conductor.client.file_client import FileUploadOptions

        execution = self._execution(context)
        task_id = context.task_id if context else ""
        previous = None
        for item in self.versions(context):
            if workspace_path(item) != path:
                continue
            # A retried delivery of the same tool call: return what it already wrote.
            if task_id and item.task_id == task_id and item.workflow_id == execution:
                return _entry(path, item), None
            previous = item
        handle = self._files().upload_bytes(
            execution,
            data,
            FileUploadOptions(
                file_name=quote("/" + path, safe=""),
                content_type=content_type,
                task_id=task_id or None,
            ),
        )
        entry = FileEntry(
            path=path,
            size=len(data),
            owner=execution,
            task_id=task_id,
            handle=handle,
            content_type=content_type,
        )
        replaced = None
        if previous is not None and previous.workflow_id != execution:
            replaced = previous.workflow_id
        return entry, replaced


UPLOADED = "UPLOADED"

GENERATED_DIR = "generated"
"""Directory for run files that no workspace tool wrote, such as generated media."""


def workspace_path(item: Any) -> Optional[str]:
    """The workspace path of a stored file, or ``None`` for any other run file.

    Workspace tools store a file under its URL-encoded absolute path
    (``%2Fnotes%2Fa.md``). Files from other producers, such as server AI tasks,
    have plain names.
    """
    name = unquote(item.file_name or "")
    if not name.startswith("/"):
        return None
    try:
        return normalize(name) or None
    except ValueError:
        return None


def _entry(path: str, item: Any, task_ref: str = "") -> FileEntry:
    return FileEntry(
        path=path,
        size=int(item.file_size or 0),
        owner=item.workflow_id or "",
        task_id=item.task_id or "",
        created_at=int(item.created_at or 0),
        handle=item.file_handle_id,
        content_type=item.content_type or "",
        task_ref=task_ref,
    )


_conductor_backend = ConductorBackend()
_local_backend = LocalBackend()


def backend() -> _Backend:
    if (os.environ.get(STORAGE_ENV) or "conductor").strip().lower() == "local":
        return _local_backend
    return _conductor_backend


# ── helpers for code outside the agent ──────────────────────────────────


def list_run_files(execution_id: str) -> Dict[str, FileEntry]:
    """Every file in a run, newest version per path. Pass the root execution id."""
    return backend().list(ToolContext(execution_id=execution_id))


def read_run_file(execution_id: str, path: str) -> str:
    """Read one file of a run as text. Pass the root execution id."""
    context = ToolContext(execution_id=execution_id)
    entry = backend().list(context).get(normalize(path))
    if entry is None:
        raise FileNotFoundError(path)
    return backend().read(context, entry).decode("utf-8")


def matches_type(content_type: str, patterns: Optional[Sequence[str]]) -> bool:
    """True when *content_type* matches one of *patterns* (``image/*``, ``application/pdf``).

    No patterns match every file. Parameters such as ``; charset=utf-8`` are ignored.
    """
    if not patterns:
        return True
    kind = (content_type or "").split(";")[0].strip().lower()
    for pattern in patterns:
        want = pattern.strip().lower()
        if want == kind or (want.endswith("/*") and kind.startswith(want[:-1])):
            return True
    return False


def export_files(
    context: Optional[ToolContext],
    dest: "os.PathLike[str] | str",
    prefix: str = "",
    types: Optional[Sequence[str]] = None,
) -> List[str]:
    """Copy the newest version of every file the caller can see into *dest*.

    Paths keep their run layout under *dest*. Pass *prefix* (a path such as
    ``"/src"``) to export one directory only, and *types* (content type patterns
    such as ``["image/*", "application/pdf"]``) to export only those files.
    Returns the exported paths. Used to run tools such as test runners over the
    workspace, and to inspect a run's files on disk.
    """
    root = Path(dest)
    want = normalize(prefix)
    store = backend()
    exported = []
    for path, entry in store.list(context).items():
        if want and path != want and not path.startswith(want + "/"):
            continue
        if not matches_type(entry.content_type, types):
            continue
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(store.read(context, entry))
        exported.append(path)
    return exported


def export_run(
    execution_id: str,
    dest: "os.PathLike[str] | str",
    prefix: str = "",
    types: Optional[Sequence[str]] = None,
) -> List[str]:
    """Copy a run's files into *dest*. Pass the root execution id.

    Workspace files keep their paths; generated files land under ``generated/``.
    *types* limits the export to matching content types, for example ``["image/*"]``.
    """
    return export_files(ToolContext(execution_id=execution_id), dest, prefix, types)


# ── report export ────────────────────────────────────────────────────────

REPORT_FORMATS: Dict[str, str] = {"pdf": ".pdf", "html": ".html", "md": ".md"}
"""Report formats and their file extensions. ``md`` is the markdown file itself;
every other format is converted by the server's ``CONVERT_DOCUMENT`` task."""

EXPORT_WORKFLOW = "deep_agent_export_report"
EXPORT_WAIT_SECONDS = 60
FILE_HANDLE_PREFIX = "conductor://file/"

_IMAGE = re.compile(r'(!\[[^\]]*\]\(\s*<?)([^)\s>]+)(>?(?:\s+"[^"]*")?\s*\))')


def export_report(
    execution_id: str,
    path: str,
    formats: Sequence[str] = ("pdf", "html", "md"),
    dest: "os.PathLike[str] | str | None" = None,
) -> List[str]:
    """Export a markdown file of a run as a report, one file per format.

    ``pdf`` and ``html`` are converted by the server, with no LLM call. Each
    result is stored as a run file next to the markdown (``/report.md`` gives
    ``/report.pdf``) and written to *dest*, which defaults to the run's
    directory under the local workspace. ``md`` writes the markdown file itself.
    Images whose source is a run file path or handle are embedded. Pass the
    root execution id. Returns the local paths written.

    The server must run with ``conductor.file-storage.enabled=true``.
    """
    wanted = [f.strip().lower() for f in formats]
    unknown = [f for f in wanted if f not in REPORT_FORMATS]
    if unknown:
        raise ValueError(
            f"unsupported report format {', '.join(unknown)}; "
            f"supported formats: {', '.join(REPORT_FORMATS)}"
        )
    context = ToolContext(execution_id=execution_id)
    store = backend()
    files = store.list(context)
    source = normalize(path)
    entry = files.get(source)
    if entry is None:
        raise FileNotFoundError(f"{path} is not a file of run {execution_id}")
    markdown = store.read(context, entry).decode("utf-8")
    stem = posixpath.splitext(source)[0]
    root = Path(dest) if dest is not None else (
        Path(os.environ.get(WORKSPACE_ENV) or DEFAULT_WORKSPACE) / execution_id
    )
    embedded: Optional[str] = None
    written = []
    for fmt in dict.fromkeys(wanted):
        target = stem + REPORT_FORMATS[fmt]
        if fmt == "md":
            data = markdown.encode("utf-8")
        else:
            if embedded is None:
                embedded = _embed_images(context, store, files, markdown)
            data, content_type = _convert(embedded, fmt)
            store.write(context, target, data, content_type)
        local = root / target
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        written.append(str(local))
    return written


def _embed_images(
    context: ToolContext, store: _Backend, files: Dict[str, FileEntry], markdown: str
) -> str:
    """Replace images that point at run files with ``data:`` URIs.

    The conversion runs in its own workflow, which cannot read the run's files.
    """
    by_handle = {e.handle: e for e in files.values() if e.handle}

    def replace(match: "re.Match[str]") -> str:
        src = match.group(2)
        entry = by_handle.get(src)
        if entry is None and src.startswith("/"):
            try:
                entry = files.get(normalize(src))
            except ValueError:
                entry = None
        if entry is None:
            return match.group(0)
        content_type = (entry.content_type or "").split(";")[0].strip() or (
            mimetypes.guess_type(entry.path)[0] or "application/octet-stream"
        )
        data = base64.b64encode(store.read(context, entry)).decode("ascii")
        return f"{match.group(1)}data:{content_type};base64,{data}{match.group(3)}"

    return _IMAGE.sub(replace, markdown)


def _convert(markdown: str, fmt: str) -> Tuple[bytes, str]:
    """Run ``CONVERT_DOCUMENT`` in a one-task workflow and download the result."""
    from conductor.client.http.models.start_workflow_request import StartWorkflowRequest

    request = StartWorkflowRequest(
        name=EXPORT_WORKFLOW,
        version=1,
        input={"markdown": markdown, "format": fmt},
        workflow_def={
            "name": EXPORT_WORKFLOW,
            "version": 1,
            "schemaVersion": 2,
            "tasks": [
                {
                    "name": "convert",
                    "taskReferenceName": "convert",
                    "type": "CONVERT_DOCUMENT",
                    "inputParameters": {
                        "markdown": "${workflow.input.markdown}",
                        "format": "${workflow.input.format}",
                    },
                }
            ],
            "outputParameters": {
                "location": "${convert.output.result.location}",
                "contentType": "${convert.output.result.contentType}",
            },
        },
    )
    run = _conductor_backend._workflows().execute_workflow(
        request, wait_for_seconds=EXPORT_WAIT_SECONDS
    )
    status = getattr(run, "status", None)
    if status != "COMPLETED":
        reason = _failure_reason(run.workflow_id) or "no reason given"
        raise RuntimeError(
            f"report conversion to {fmt} did not complete "
            f"(workflow {getattr(run, 'workflow_id', '')}, status {status}): {reason}"
        )
    output = getattr(run, "output", None) or {}
    location = output.get("location") or ""
    if not location.startswith(FILE_HANDLE_PREFIX):
        raise RuntimeError(
            f"the server stored the {fmt} report at {location!r}, outside file storage; "
            "set conductor.file-storage.enabled=true on the server to export reports"
        )
    data = _conductor_backend._files().download_bytes(run.workflow_id, location)
    return data, output.get("contentType") or "application/octet-stream"


def _failure_reason(workflow_id: str) -> str:
    try:
        wf = _conductor_backend._workflows().get_workflow(workflow_id, include_tasks=False)
    except Exception:
        return ""
    return getattr(wf, "reason_for_incompletion", None) or ""
