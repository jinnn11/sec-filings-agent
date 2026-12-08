"""Gradio demo: ask a question, watch the agent's tool calls, get the answer with the
releases it cited.

  python app.py          (needs index/ built and MODEL_API_KEY set)
"""

from __future__ import annotations

import os
import queue
import threading

import gradio as gr

from secagent import data, questions, systems
from secagent.retrieve import Retriever

MODEL = os.environ.get("AGENT_MODEL", "claude-haiku-5-5")
EFFORT = os.environ.get("AGENT_EFFORT", "medium")
retriever = Retriever()

EXAMPLES = [
    q.question for q in questions.load()[:40]
    if q.qtype in ("yoy_pct", "two_quarter", "cross_company", "multi_quarter_sum")
][:6]


def describe(step: dict) -> str:
    name, args = step["tool"], step["input"]
    if name == "submit_answer":
        return "**submit_answer**"
    arg = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = step.get("output", "")
    short = out if len(out) < 700 else out[:700] + " ..."
    return f"**{name}**({arg})\n```\n{short}\n```"


def money(v: float, unit_hint: str) -> str:
    if unit_hint == "percent":
        return f"{v:,.2f}%"
    if abs(v) >= 1e6:
        return f"${v / 1e6:,.1f} million"
    return f"${v:,.2f}"


def ask(question: str):
    if not question.strip():
        yield "", ""
        return
    q = questions.Question("demo", "demo", question, 0.0, "", 0.0, [], [], "")
    events: queue.Queue = queue.Queue()
    result: dict = {}

    def work():
        try:
            result["a"] = systems.agent(q, MODEL, EFFORT, retriever, on_step=events.put)
        except Exception as e:  # noqa: BLE001
            result["err"] = str(e)
        events.put(None)

    threading.Thread(target=work, daemon=True).start()
    log: list[str] = []
    while (step := events.get()) is not None:
        log.append(f"{len(log) + 1}. " + describe(step))
        yield "\n\n".join(log), "*working...*"
    if "err" in result:
        yield "\n\n".join(log), f"Error: {result['err']}"
        return
    a = result["a"]
    raw = a.raw
    unit = "percent" if "percent" in question.lower() else ""
    answer = "No answer found." if a.value is None else money(a.value, unit)
    cites = []
    for acc in raw.get("sources", []):
        r = data.releases().get(acc)
        if r:
            cik = int(r.cik)
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
            cites.append(f"- [{acc}]({url}): {r.label}")
    final = (
        f"### {answer}\n\n{raw.get('note', '')}\n\n**Cited releases**\n" + ("\n".join(cites) or "- none")
        + f"\n\n<sub>{a.meter.calls} model calls, {a.tool_calls} tool calls, "
        f"{a.meter.input_tokens + a.meter.output_tokens:,} tokens, ${a.meter.dollars:.4f}, "
        f"{a.meter.seconds:.1f}s in the model ({MODEL})</sub>"
    )
    yield "\n\n".join(log), final


with gr.Blocks(title="SEC earnings agent") as demo:
    gr.Markdown(
        "# SEC earnings release agent\n"
        "Ask about revenue, net income or diluted EPS in S&P 500 companies' earnings "
        "press releases (2023-2026). The agent lists and searches releases, reads "
        "them, does the arithmetic with a calculator and cites its sources."
    )
    box = gr.Textbox(label="Question", lines=2)
    gr.Examples(EXAMPLES, inputs=box)
    go = gr.Button("Ask", variant="primary")
    with gr.Row():
        steps = gr.Markdown(label="Agent steps")
        answer = gr.Markdown(label="Answer")
    go.click(ask, box, [steps, answer])
    box.submit(ask, box, [steps, answer])

if __name__ == "__main__":
    demo.launch()
