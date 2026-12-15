"""Tests for the deep agent's Conductor file backend.

Uses a real in-process HTTP server (no mocks, per repo test policy) that emulates
the file API and the workflow API. ``GET /api/files/{workflowId}/search`` returns a
``SearchResult`` of only the files that workflow owns. ``GET /api/workflow/{id}``
returns the parent id and the sub-workflow tasks, so the client can find the
workflow family. Downloads follow the server's family rule: a workflow may read
files owned by itself, its ancestors and its descendants.
"""

import base64
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from conductor.ai.agents import deep_files
from conductor.ai.agents.deep import (
    STORAGE_ENV,
    SUBAGENTS_ENV,
    edit_file,
    ls,
    read_file,
    write_file,
)
from conductor.ai.agents.tool import ToolContext

# root has two sub-agent executions; they are siblings. sub-a has a sub-agent of its own.
PARENTS = {"sub-a": "root", "sub-b": "root", "sub-a-1": "sub-a"}


def family(wf):
    """The server's rule: the workflow, every ancestor and every descendant, not siblings."""
    out = {wf}
    p = wf
    while p in PARENTS:
        p = PARENTS[p]
        out.add(p)
    children = [wf]
    while children:
        current = children.pop()
        for c, parent in PARENTS.items():
            if parent == current and c not in out:
                out.add(c)
                children.append(c)
    return out


class _State:
    def reset(self):
        self.records = {}
        self.content = {}
        self.clock = 0
        self.base = ""
        self.workflow_gets = 0
        self.tasks = {}  # workflow id -> extra tasks [{"taskId", "referenceTaskName"}]
        self.executions = []  # bodies of POST /api/workflow/execute/...
        self.convert = None  # how the fake CONVERT_DOCUMENT behaves; see fake_convert
        self.reasons = {}  # workflow id -> reasonForIncompletion


STATE = _State()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_POST(self):
        if urlparse(self.path).path.startswith("/api/workflow/execute/"):
            body = json.loads(self._body())
            STATE.executions.append(body)
            return self._json(200, STATE.convert(body))
        if self.path == "/api/files":
            req = json.loads(self._body())
            STATE.clock += 1
            file_id = f"f{STATE.clock}"
            STATE.records[file_id] = {
                "fileHandleId": f"conductor://file/{file_id}",
                "fileName": req.get("fileName"),
                "workflowId": req["workflowId"],
                "taskId": req.get("taskId"),
                "contentType": req.get("contentType"),
                "storageType": "CONDUCTOR",
                "uploadStatus": "UPLOADING",
                "createdAt": STATE.clock,
            }
            return self._json(201, {
                **STATE.records[file_id],
                "uploadUrl": f"{STATE.base}/api/files/content/{req['workflowId']}/{file_id}",
            })
        m = re.fullmatch(r"/api/files/([^/]+)/([^/]+)/upload-complete", self.path)
        if m:
            rec = STATE.records[m.group(2)]
            rec["uploadStatus"] = "UPLOADED"
            rec["fileSize"] = len(STATE.content.get(m.group(2), b""))
            return self._json(200, {"uploadStatus": "UPLOADED"})
        return self._json(404, {})

    def do_PUT(self):
        m = re.fullmatch(r"/api/files/content/([^/]+)/([^/]+)", self.path)
        STATE.content[m.group(2)] = self._body()
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        m = re.fullmatch(r"/api/files/([^/]+)/search", url.path)
        if m:
            query = parse_qs(url.query)
            caller = m.group(1)
            start = int(query.get("start", ["0"])[0])
            size = int(query.get("size", ["100"])[0])  # the server's default page
            items = [r for r in STATE.records.values()
                     if r["uploadStatus"] == "UPLOADED" and r["workflowId"] == caller]
            results = sorted(items, key=lambda r: r["createdAt"])
            return self._json(200, {"totalHits": len(results),
                                    "results": results[start:start + size]})
        m = re.fullmatch(r"/api/workflow/([^/]+)", url.path)
        if m:
            STATE.workflow_gets += 1
            wf = m.group(1)
            tasks = [{"taskType": "SUB_WORKFLOW", "subWorkflowId": c,
                      "taskId": f"call-{c}", "referenceTaskName": f"call_{c}"}
                     for c, parent in PARENTS.items() if parent == wf]
            tasks += STATE.tasks.get(wf, [])
            return self._json(200, {"workflowId": wf,
                                    "parentWorkflowId": PARENTS.get(wf),
                                    "reasonForIncompletion": STATE.reasons.get(wf),
                                    "tasks": tasks})
        m = re.fullmatch(r"/api/files/content/([^/]+)/([^/]+)", url.path)
        if m:
            data = STATE.content[m.group(2)]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        m = re.fullmatch(r"/api/files/([^/]+)/([^/]+)", url.path)
        if m:
            caller, file_id = m.groups()
            if STATE.records[file_id]["workflowId"] not in family(caller):
                return self._json(403, {"message": "forbidden"})
            return self._json(200, STATE.records[file_id])
        m = re.fullmatch(r"/api/files/([^/]+)/([^/]+)/download-url", url.path)
        if m:
            caller, file_id = m.groups()
            if STATE.records[file_id]["workflowId"] not in family(caller):
                return self._json(403, {"message": "forbidden"})
            return self._json(200, {"downloadUrl":
                                    f"{STATE.base}/api/files/content/{caller}/{file_id}"})
        return self._json(404, {})


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


@pytest.fixture
def files(server, monkeypatch):
    STATE.reset()
    STATE.base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("CONDUCTOR_SERVER_URL", f"{STATE.base}/api")
    monkeypatch.setenv(STORAGE_ENV, "conductor")
    monkeypatch.setenv(SUBAGENTS_ENV, '["analyst"]')
    # A fresh client per test so it picks up this server's URL.
    monkeypatch.setattr(deep_files, "_conductor_backend", deep_files.ConductorBackend())
    return STATE


def ctx(execution_id="root", agent_name="planner", task_id="t1"):
    return ToolContext(execution_id=execution_id, agent_name=agent_name, task_id=task_id)


def test_write_then_read_and_list(files):
    out = write_file.__wrapped__(path="notes/a.md", content="one\ntwo", context=ctx())
    assert out == {"path": "/notes/a.md", "bytes": 7}

    assert read_file.__wrapped__(path="/notes/a.md", context=ctx())["content"] == "one\ntwo"
    listing = ls.__wrapped__(path="notes", context=ctx())
    assert listing["entries"] == [
        {"name": "a.md", "type": "file", "size": 7, "written_by": "you",
         "content_type": "text/plain; charset=utf-8", "handle": "conductor://file/f1"}
    ]
    # The absolute path travels in the file name, encoded so it has no slash.
    assert next(iter(files.records.values()))["fileName"] == "%2Fnotes%2Fa.md"


def test_newest_version_wins_and_versions_are_kept(files):
    write_file.__wrapped__(path="r.md", content="v1", context=ctx(task_id="t1"))
    write_file.__wrapped__(path="r.md", content="v2", context=ctx(task_id="t2"))

    assert read_file.__wrapped__(path="r.md", context=ctx())["content"] == "v2"
    assert len(files.records) == 2


def test_newest_version_is_found_on_a_later_page(files, monkeypatch):
    monkeypatch.setattr(deep_files, "LIST_PAGE_SIZE", 2)
    for i in range(3):
        write_file.__wrapped__(path="r.md", content=f"v{i}", context=ctx(task_id=f"t{i}"))

    assert read_file.__wrapped__(path="r.md", context=ctx())["content"] == "v2"
    assert len(deep_files.ConductorBackend().versions(ctx())) == 3


def test_retried_write_does_not_create_another_version(files):
    write_file.__wrapped__(path="r.md", content="v1", context=ctx(task_id="t1"))
    write_file.__wrapped__(path="r.md", content="v1", context=ctx(task_id="t1"))

    assert len(files.records) == 1


def test_retried_edit_is_not_applied_twice(files):
    write_file.__wrapped__(path="r.md", content="a b", context=ctx(task_id="t1"))
    first = edit_file.__wrapped__(
        path="r.md", old_string="a", new_string="z", context=ctx(task_id="t2")
    )
    again = edit_file.__wrapped__(
        path="r.md", old_string="a", new_string="z", context=ctx(task_id="t2")
    )

    assert first["replacements"] == 1
    assert again["note"] == "already applied"
    assert read_file.__wrapped__(path="r.md", context=ctx())["content"] == "z b"
    assert len(files.records) == 2


def test_parent_and_subagent_see_each_others_files(files):
    sub = ctx(execution_id="sub-a", agent_name="analyst", task_id="s1")
    out = write_file.__wrapped__(path="result.md", content="r", context=sub)
    assert out["path"] == "/subagents/analyst-sub-a/result.md"

    parent = ctx()
    got = read_file.__wrapped__(path=out["path"], context=parent)
    assert got["content"] == "r"
    assert ls.__wrapped__(path=out["path"].rsplit("/", 1)[0], context=parent)["entries"][0][
        "written_by"
    ] == "another agent (sub-a)"

    write_file.__wrapped__(path="/brief.md", content="b", context=parent)
    assert read_file.__wrapped__(path="/brief.md", context=sub)["content"] == "b"


def test_sibling_subagents_do_not_see_each_others_files(files):
    a = ctx(execution_id="sub-a", agent_name="analyst", task_id="s1")
    b = ctx(execution_id="sub-b", agent_name="analyst", task_id="s2")
    path = write_file.__wrapped__(path="result.md", content="r", context=a)["path"]

    assert read_file.__wrapped__(path=path, context=b)["error"] == "no such file"


def test_files_are_shared_along_the_whole_chain(files):
    grandchild = ctx(execution_id="sub-a-1", agent_name="analyst", task_id="g1")
    path = write_file.__wrapped__(path="deep.md", content="g", context=grandchild)["path"]
    write_file.__wrapped__(path="/brief.md", content="b", context=ctx())

    # Two levels apart, both ways.
    assert read_file.__wrapped__(path=path, context=ctx())["content"] == "g"
    assert read_file.__wrapped__(path="/brief.md", context=grandchild)["content"] == "b"
    # sub-b is the grandchild's parent's sibling, so not in its chain.
    uncle = ctx(execution_id="sub-b", agent_name="analyst", task_id="s2")
    assert read_file.__wrapped__(path=path, context=uncle)["error"] == "no such file"


def test_overwriting_another_agents_version_is_reported(files):
    write_file.__wrapped__(path="/shared.md", content="sub", context=ctx("sub-a", "x", "s1"))
    out = write_file.__wrapped__(path="/shared.md", content="parent", context=ctx())

    assert out["note"] == "This replaced a version written by another agent (sub-a)."


def test_read_run_file_and_list_run_files(files):
    write_file.__wrapped__(path="report.md", content="final", context=ctx())

    assert deep_files.read_run_file("root", "/report.md") == "final"
    assert list(deep_files.list_run_files("root")) == ["report.md"]


def test_export_run_downloads_every_visible_file(files, tmp_path):
    write_file.__wrapped__(path="/src/m.py", content="x = 1", context=ctx())
    sub = ctx(execution_id="sub-a", agent_name="analyst", task_id="s1")
    tests = write_file.__wrapped__(path="test_m.py", content="t", context=sub)["path"]

    exported = deep_files.export_run("root", tmp_path)

    assert sorted(exported) == sorted(["src/m.py", tests.lstrip("/")])
    assert (tmp_path / "src" / "m.py").read_text() == "x = 1"


def generated(files, workflow, name, content_type, data=b"bytes", task_ref=None,
              status="UPLOADED"):
    """Store a file the way a server AI task or a worker does: a plain name."""
    files.clock += 1
    file_id = f"g{files.clock}"
    task_id = f"task-{file_id}" if task_ref else None
    if task_ref:
        files.tasks.setdefault(workflow, []).append(
            {"taskType": "GENERATE_IMAGE", "taskId": task_id, "referenceTaskName": task_ref})
    files.records[file_id] = {
        "fileHandleId": f"conductor://file/{file_id}",
        "fileName": name,
        "workflowId": workflow,
        "taskId": task_id,
        "contentType": content_type,
        "storageType": "CONDUCTOR",
        "uploadStatus": status,
        "fileSize": len(data),
        "createdAt": files.clock,
    }
    files.content[file_id] = data
    return f"conductor://file/{file_id}"


def test_generated_files_are_run_files_under_generated(files):
    write_file.__wrapped__(path="/notes/sources.md", content="s", context=ctx())
    handle = generated(files, "root", "abc.pdf", "application/pdf", task_ref="make_pdf")

    listed = deep_files.list_run_files("root")

    assert sorted(listed) == ["generated/make_pdf/abc.pdf", "notes/sources.md"]
    pdf = listed["generated/make_pdf/abc.pdf"]
    assert (pdf.content_type, pdf.task_ref, pdf.handle, pdf.size) == (
        "application/pdf", "make_pdf", handle, 5)
    assert listed["notes/sources.md"].content_type == "text/plain; charset=utf-8"


def test_a_file_with_no_task_goes_directly_under_generated(files):
    generated(files, "root", "data.csv", "text/csv")

    assert list(deep_files.list_run_files("root")) == ["generated/data.csv"]


def test_a_failed_upload_is_not_a_run_file(files):
    generated(files, "root", "half.mp3", "audio/mpeg", task_ref="speak", status="FAILED")
    generated(files, "root", "ok.mp3", "audio/mpeg", task_ref="speak")

    assert list(deep_files.list_run_files("root")) == ["generated/speak/ok.mp3"]


def test_a_sub_agents_generated_file_is_listed_from_the_root(files):
    generated(files, "sub-a-1", "x.png", "image/png", task_ref="draw")

    listed = deep_files.list_run_files("root")

    assert list(listed) == ["generated/draw/x.png"]
    assert listed["generated/draw/x.png"].owner == "sub-a-1"


def test_a_sub_agent_sees_its_parents_generated_file(files):
    generated(files, "root", "x.png", "image/png", task_ref="draw")

    assert list(deep_files.list_run_files("sub-a")) == ["generated/draw/x.png"]


def test_export_run_filters_by_content_type(files, tmp_path):
    write_file.__wrapped__(path="/report.md", content="r", context=ctx())
    generated(files, "root", "x.png", "image/png", task_ref="draw")
    generated(files, "root", "y.jpeg", "image/jpeg", task_ref="draw")
    generated(files, "root", "s.mp3", "audio/mpeg", task_ref="speak")

    images = deep_files.export_run("root", tmp_path / "img", types=["image/*"])
    audio = deep_files.export_run("root", tmp_path / "mp3", types=["audio/mpeg"])
    everything = deep_files.export_run("root", tmp_path / "all")

    assert sorted(images) == ["generated/draw/x.png", "generated/draw/y.jpeg"]
    assert audio == ["generated/speak/s.mp3"]
    assert (tmp_path / "mp3" / "generated" / "speak" / "s.mp3").read_bytes() == b"bytes"
    assert sorted(everything) == [
        "generated/draw/x.png", "generated/draw/y.jpeg", "generated/speak/s.mp3", "report.md"]


def test_a_type_pattern_ignores_parameters():
    assert deep_files.matches_type("text/plain; charset=utf-8", ["text/*"])
    assert not deep_files.matches_type("application/pdf", ["image/*"])
    assert deep_files.matches_type("", None)


PNG = b"\x89PNG\r\n\x1a\n\x00\x00"


def test_ls_shows_generated_files_with_type_and_handle(files):
    handle = generated(files, "root", "x.png", "image/png", data=PNG, task_ref="draw")

    top = ls.__wrapped__(path="/generated", context=ctx())
    inner = ls.__wrapped__(path="/generated/draw", context=ctx())

    assert top["entries"] == [{"name": "draw", "type": "dir", "size": 0}]
    assert inner["entries"] == [{"name": "x.png", "type": "file", "size": len(PNG),
                                 "written_by": "you", "content_type": "image/png",
                                 "handle": handle}]


def test_read_file_returns_metadata_for_an_image(files):
    handle = generated(files, "root", "x.png", "image/png", data=PNG, task_ref="draw")

    out = read_file.__wrapped__(path="/generated/draw/x.png", context=ctx())

    assert out == {"path": "/generated/draw/x.png", "content_type": "image/png",
                   "size": len(PNG), "handle": handle,
                   "note": "This file is not text, so its content is not shown."}


def test_read_file_returns_the_text_of_a_generated_text_file(files):
    generated(files, "root", "data.csv", "text/csv", data=b"a,b\n1,2")

    assert read_file.__wrapped__(path="/generated/data.csv", context=ctx())["content"] == "a,b\n1,2"


def test_read_file_with_no_content_type_decides_by_the_bytes(files):
    generated(files, "root", "notes", None, data=b"plain words")
    generated(files, "root", "blob", None, data=PNG)

    assert read_file.__wrapped__(path="/generated/notes", context=ctx())["content"] == "plain words"
    blob = read_file.__wrapped__(path="/generated/blob", context=ctx())
    assert "content" not in blob
    assert blob["content_type"] == "application/octet-stream"


def fake_convert(files, status="COMPLETED", location=None):
    """Make sync execute act like a one-task CONVERT_DOCUMENT workflow."""

    def convert(body):
        files.clock += 1
        wf = f"export-{files.clock}"
        fmt = body["input"]["format"]
        out = {"workflowId": wf, "status": status}
        if status != "COMPLETED":
            files.reasons[wf] = "converter failed"
            return out
        loc = location
        if loc is None:
            content = f"{fmt}:{body['input']['markdown']}".encode()
            loc = generated(files, wf, f"x.{fmt}", f"application/{fmt}", data=content)
        out["output"] = {"location": loc, "contentType": f"application/{fmt}"}
        return out

    files.convert = convert


def test_export_report_writes_every_format(files, tmp_path):
    write_file.__wrapped__(path="/out/report.md", content="# Title", context=ctx())
    fake_convert(files)

    local = deep_files.export_report("root", "/out/report.md", dest=tmp_path)

    assert local == [str(tmp_path / "out" / f"report.{e}") for e in ("pdf", "html", "md")]
    assert (tmp_path / "out" / "report.pdf").read_bytes() == b"pdf:# Title"
    assert (tmp_path / "out" / "report.html").read_bytes() == b"html:# Title"
    assert (tmp_path / "out" / "report.md").read_text() == "# Title"
    listed = deep_files.list_run_files("root")
    assert listed["out/report.pdf"].content_type == "application/pdf"
    assert listed["out/report.html"].owner == "root"
    body = files.executions[0]
    assert body["workflowDef"]["tasks"][0]["type"] == "CONVERT_DOCUMENT"
    assert [b["input"]["format"] for b in files.executions] == ["pdf", "html"]


def test_export_report_md_only_starts_no_workflow(files, tmp_path):
    write_file.__wrapped__(path="/report.md", content="text", context=ctx())

    assert deep_files.export_report("root", "report.md", formats=["md"], dest=tmp_path) == [
        str(tmp_path / "report.md")]
    assert files.executions == []


def test_export_report_defaults_to_the_local_workspace(files, tmp_path, monkeypatch):
    monkeypatch.setenv(deep_files.WORKSPACE_ENV, str(tmp_path))
    write_file.__wrapped__(path="/report.md", content="text", context=ctx())

    local = deep_files.export_report("root", "/report.md", formats=["md"])

    assert local == [str(tmp_path / "root" / "report.md")]


def test_export_report_of_a_missing_file_starts_no_workflow(files, tmp_path):
    with pytest.raises(FileNotFoundError, match="/nope.md"):
        deep_files.export_report("root", "/nope.md", dest=tmp_path)
    assert files.executions == []


def test_export_report_refuses_an_unknown_format(files, tmp_path):
    with pytest.raises(ValueError, match="supported formats: pdf, html, md"):
        deep_files.export_report("root", "/report.md", formats=("docx",), dest=tmp_path)


def test_export_report_names_the_cause_when_conversion_fails(files, tmp_path):
    write_file.__wrapped__(path="/report.md", content="text", context=ctx())
    fake_convert(files, status="FAILED")

    with pytest.raises(RuntimeError, match="did not complete.*FAILED.*converter failed"):
        deep_files.export_report("root", "/report.md", formats=["pdf"], dest=tmp_path)


def test_export_report_says_to_enable_file_storage(files, tmp_path):
    write_file.__wrapped__(path="/report.md", content="text", context=ctx())
    fake_convert(files, location="/home/conductor/worker-payload/x.pdf")

    with pytest.raises(RuntimeError, match="conductor.file-storage.enabled=true"):
        deep_files.export_report("root", "/report.md", formats=["pdf"], dest=tmp_path)


def test_export_report_embeds_run_file_images(files, tmp_path):
    handle = generated(files, "sub-a", "x.png", "image/png", data=PNG, task_ref="draw")
    md = ("![a](/generated/draw/x.png)\n![b](" + handle + ' "t")\n'
          "![c](https://example.com/c.png)\n![d](/missing.png)")
    write_file.__wrapped__(path="/report.md", content=md, context=ctx())
    fake_convert(files)

    deep_files.export_report("root", "/report.md", formats=["html"], dest=tmp_path)

    sent = files.executions[0]["input"]["markdown"]
    uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert sent == (f"![a]({uri})\n![b]({uri} \"t\")\n"
                    "![c](https://example.com/c.png)\n![d](/missing.png)")
    # The markdown file itself is not changed.
    assert deep_files.read_run_file("root", "/report.md") == md


@pytest.mark.parametrize("path", ["/generated/chart.svg", "/generated", "generated/a/b.md"])
def test_no_agent_writes_under_generated(files, path):
    with pytest.raises(ValueError, match="/generated holds files that tools generated"):
        write_file.__wrapped__(path=path, content="x", context=ctx())
    assert files.records == {}


def test_edit_under_generated_is_refused(files):
    generated(files, "root", "data.csv", "text/csv", data=b"a,b")

    with pytest.raises(ValueError, match="/generated holds files"):
        edit_file.__wrapped__(path="/generated/data.csv", old_string="a", new_string="c",
                              context=ctx())
