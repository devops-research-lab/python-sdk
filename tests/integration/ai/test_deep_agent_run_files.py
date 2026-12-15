"""Run files of a deep agent: generated media is listed and exported with the workspace,
and a workspace markdown file is exported as a report.

Needs a server with ``conductor.file-storage.enabled=true`` and an OpenAI key
configured on the server. Run with::

    CONDUCTOR_SERVER_URL=http://localhost:8080/api \
        pytest tests/integration/ai/test_deep_agent_run_files.py
"""

import os

import pytest

from conductor.ai.agents import deep_files
from conductor.ai.agents.deep import deep_agent
from conductor.ai.agents.tool import ToolContext, audio_tool, image_tool

from tests.integration.ai.conftest import DEFAULT_MODEL

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="needs OPENAI_API_KEY (the server generates the image and the audio)",
)

PROMPT = (
    "Do exactly these steps and nothing else. "
    "1. Call draw with prompt 'a small blue square on a white background'. "
    "2. Call speak with text 'The report is ready.' and voice 'alloy'. "
    "3. Write /summary.md containing one line: done. "
    "Then reply with the word done."
)


@pytest.fixture(scope="module")
def run_id(runtime):
    agent = deep_agent(
        name="run_files_media",
        model=DEFAULT_MODEL,
        tools=[
            image_tool(name="draw", description="Draw an image from a prompt.",
                       llm_provider="openai", model="gpt-image-2"),
            audio_tool(name="speak", description="Speak a short text aloud.",
                       llm_provider="openai", model="tts-1"),
        ],
        max_turns=4,
    )
    # The model may repeat a media call before it stops, so the run can end at
    # the turn limit; the files it produced are what this test checks.
    result = runtime.run(agent, PROMPT)
    assert result.execution_id, result.error
    return result.execution_id


def test_generated_image_and_audio_are_run_files(run_id):
    files = deep_files.list_run_files(run_id)

    generated = {p: e for p, e in files.items() if p.startswith("generated/")}
    images = [p for p, e in generated.items() if e.content_type.startswith("image/")]
    audio = [p for p, e in generated.items() if e.content_type.startswith("audio/")]
    assert images, files
    assert audio, files
    assert all(e.handle.startswith("conductor://file/") for e in generated.values())
    assert "summary.md" in files


def test_export_run_with_a_type_filter_writes_only_the_image(run_id, tmp_path):
    images = sorted(p for p, e in deep_files.list_run_files(run_id).items()
                    if e.content_type.startswith("image/"))

    exported = deep_files.export_run(run_id, tmp_path, types=["image/*"])

    assert images and sorted(exported) == images
    assert sorted(p.relative_to(tmp_path).as_posix()
                  for p in tmp_path.rglob("*") if p.is_file()) == images
    assert all((tmp_path / p).stat().st_size > 0 for p in images)


def test_export_report_embeds_the_generated_image(run_id, tmp_path):
    files = deep_files.list_run_files(run_id)
    image = sorted(p for p, e in files.items() if e.content_type.startswith("image/"))[0]
    markdown = (
        "# Run report\n\n| Item | Count |\n|---|---|\n| images | 1 |\n\n"
        f"![figure](/{image})\n"
    )
    deep_files.backend().write(ToolContext(execution_id=run_id), "report.md", markdown.encode())

    local = deep_files.export_report(run_id, "/report.md", dest=tmp_path)

    assert local == [str(tmp_path / f"report.{e}") for e in ("pdf", "html", "md")]
    pdf = (tmp_path / "report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/Image" in pdf
    html = (tmp_path / "report.html").read_text()
    assert html.startswith("<!DOCTYPE html>") and "<table>" in html
    assert 'src="data:image/' in html
    assert (tmp_path / "report.md").read_text() == markdown
    listed = deep_files.list_run_files(run_id)
    assert listed["report.pdf"].content_type == "application/pdf"
    assert listed["report.html"].content_type.startswith("text/html")
