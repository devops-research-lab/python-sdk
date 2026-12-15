"""Deep agent — research a market and write a report for an investment banker.

The lead agent gets two sentences of instructions, web_search and web_fetch, and
one sub-agent that profiles a company. The harness supplies the rest: a plan, a
file workspace shared with the sub-agents, and the rule that long material goes
to files.

web_search and web_fetch are the server's tools: the server runs the search on
the agent's own model and reads a page (HTML, PDF or text) as text, a page of
lines at a time or only the lines that mention some words. No worker runs them.
deep_agent_research_harness.py uses them too.

The lead also draws one figure for the report and records a short spoken
summary. The server generates both and keeps them as run files under
/generated/. After the run, the report is exported as PDF, HTML and markdown,
with the figure in it, and every run file is downloaded.

Requirements:
    - Conductor server with LLM support and the web_search and web_fetch tools
    - conductor.file-storage.enabled=true on the server, and its GET /api/files/{workflowId}/search listing
    - CONDUCTOR_SERVER_URL=http://localhost:8080/api as environment variable
    - CONDUCTOR_AGENT_LLM_MODEL=openai/gpt-6-luna as environment variable; web_search
      needs an OpenAI or Anthropic model
    - An OpenAI key on the server, for the figure (gpt-image-2) and the audio (tts-1)

MAX_COMPANIES bounds the run; a full "find all" run takes a long time.

Each tool worker runs WORKER_THREADS threads, so the sub-agents' file tools do
not queue behind one another.
"""

import dataclasses
from pathlib import Path

from conductor.ai.agents import Agent, AgentConfig, AgentRuntime, EventType
from conductor.ai.agents.deep import (
    deep_agent,
    export_report,
    export_run,
    list_run_files,
    read_run_file,
)
from conductor.ai.agents.tool import ToolDef, audio_tool, image_tool
from settings import settings

MAX_COMPANIES = 5
WORKER_THREADS = 10

TASK = (
    "Find all the neocloud companies and prepare a detailed report for an "
    "investment banker."
)

# The server's tools; the server fills in their descriptions and input schemas.
web_search = ToolDef(name="web_search", tool_type="web_search")
web_fetch = ToolDef(name="web_fetch", tool_type="web_fetch")

# The model gives only the prompt. The size is fixed: gpt-image-2 accepts only
# sizes whose sides are multiples of 16 above a minimum pixel count.
draw_figure = image_tool(
    name="draw_figure",
    description="Draw one figure, such as a chart, from a precise description.",
    llm_provider="openai",
    model="gpt-image-2",
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Exact description of the figure."}
        },
        "required": ["prompt"],
    },
    size="1536x1024",
    width=1536,
    height=1024,
    n=1,
)
speak_summary = audio_tool(
    name="speak_summary",
    description="Record a short spoken summary from text.",
    llm_provider="openai",
    model="tts-1",
)


company_profiler = Agent(
    name="company_profiler",
    model=settings.llm_model,
    instructions=(
        "You research one company for an investment banker. Write what you find "
        "to profile.md, with the source URL for every fact. Cite only pages you read "
        "with web_fetch; mark a figure you saw only in a search result as unverified. "
        "Use the company's latest disclosures as of today and give the date of every figure."
    ),
    tools=[web_search, web_fetch],
    metadata={"description": "Researches one company and writes a sourced profile."},
)

agent = deep_agent(
    name="research_lead",
    model=settings.llm_model,
    instructions=(
        "You are a research analyst. First build the full list of companies with "
        "web_search and save it to candidates.md. Then use company_profiler for the "
        f"{MAX_COMPANIES} most important ones. Write the report to report.md with sources, "
        "and say which figures could not be checked against a page that was read. "
        "Every figure must be the latest available as of today, with its date. "
        "Draw one figure with draw_figure, find its path with ls('/generated'), and "
        "show it in report.md as a markdown image with that path. Finally record a "
        "spoken summary of at most three sentences with speak_summary."
    ),
    # The lead gets web_fetch too: the built-in search returns short snippets, so a list
    # page has to be opened to build the candidate list instead of searched for piecemeal.
    tools=[web_search, web_fetch, draw_figure, speak_summary],
    subagents=[company_profiler],
    max_turns=80,
)


if __name__ == "__main__":
    config = dataclasses.replace(AgentConfig.from_env(), worker_thread_count=WORKER_THREADS)
    with AgentRuntime(settings=config) as runtime:
        handle = runtime.start(agent, TASK)
        print(f"Started: {handle.execution_id}\n")

        for event in handle.stream():
            if event.type == EventType.TOOL_CALL:
                print(f"  [tool_call] {event.tool_name}({str(event.args)[:100]})")
            elif event.type == EventType.TOOL_RESULT:
                print(f"  [tool_result] {event.tool_name} -> {str(event.result)[:160]}")
            elif event.type == EventType.DONE:
                print(f"\nDone: {event.output}")

        print("\nRun files:")
        for path, entry in list_run_files(handle.execution_id).items():
            print(f"  /{path}  {entry.content_type}  {entry.size} bytes")

        out = Path("workspace") / f"research-{handle.execution_id}"
        try:
            for local in export_report(handle.execution_id, "/report.md", dest=out):
                print(f"Report: {Path(local).resolve()}")
        except FileNotFoundError:
            print("(no report.md to export)")
        export_run(handle.execution_id, out)
        print(f"\nDownloaded every run file to {out.resolve()}")
        try:
            print("--- /report.md ---")
            print(read_run_file(handle.execution_id, "/report.md"))
        except FileNotFoundError:
            print("(no report.md)")
