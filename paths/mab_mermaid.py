import marimo

__generated_with = "0.20.1"
app = marimo.App(width="columns", layout_file="layouts/mab_mermaid.grid.json")


@app.cell(column=0)
def _():
    import marimo as mo
    from dotenv import load_dotenv
    from pathlib import Path
    import inspect
    import os
    from typing import List, Tuple, Literal
    import subprocess
    import tempfile

    ROOT = Path(__file__).resolve().parents[1]
    load_dotenv(dotenv_path=ROOT / ".env")

    from langchain_xai import ChatXAI
    from langchain_core.runnables import RunnableLambda
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser, BaseOutputParser
    from langchain_core.globals import set_debug, set_verbose
    import numpy as np
    import json
    import re
    from pydantic import BaseModel, Field
    import asyncio

    xai = ChatXAI(api_key=os.getenv("XAI_API_KEY"), model="grok-4-fast-non-reasoning")
    return (
        BaseModel,
        BaseOutputParser,
        ChatPromptTemplate,
        Field,
        Literal,
        Path,
        RunnableLambda,
        StrOutputParser,
        asyncio,
        mo,
        re,
        set_debug,
        subprocess,
        tempfile,
        xai,
    )


@app.cell
def _(mo):
    # set_debug(True)
    debug_option = mo.ui.checkbox(label=" set debugger")
    debug_option
    return (debug_option,)


@app.cell
def _(debug_option, set_debug):
    set_debug(debug_option.value)
    return


@app.cell
def _(BaseOutputParser, Literal, Path, mo, subprocess, tempfile):
    from typing import ClassVar

    class MarimoOutputParser(BaseOutputParser):
        kind: Literal["str", "mermaid"] = "str"
        INIT_HEADER: ClassVar[str] = "%%{init: {'theme': 'base', 'look': 'handDrawn'}}%%"

        def _to_text(self, value) -> str:
            if isinstance(value, str):
                return value
            if hasattr(value, "content"):
                content = value.content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = []
                    for item in content:
                        if isinstance(item, str):
                            parts.append(item)
                        elif isinstance(item, dict) and "text" in item:
                            parts.append(str(item["text"]))
                    if parts:
                        return "\n".join(parts)
            if isinstance(value, list):
                return "\n".join(str(item) for item in value)
            return str(value)

        def _strip_mermaid_fences(self, value: str) -> str:
            raw = value.strip()
            if raw.startswith("```mermaid") and raw.endswith("```"):
                return raw[len("```mermaid") : -3].strip()
            if raw.startswith("```") and raw.endswith("```"):
                return raw[3:-3].strip()
            return value

        def _first_content_line(self, value: str) -> str:
            for line in value.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                return s
            return ""

        def _supports_init_header(self, value: str) -> bool:
            first = self._first_content_line(value)
            return (
                first.startswith("graph ")
                or first.startswith("flowchart ")
                or first.startswith("stateDiagram")
                or first.startswith("mindmap")
            )

        def _apply_init_header(self, value: str) -> str:
            if value.lstrip().startswith("%%{init:"):
                return value
            if self._supports_init_header(value):
                return f"{self.INIT_HEADER}\n{value}"
            return value

        def _render_svg_html(self, payload: str):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                input_file = tmp_path / "diagram.mmd"
                output_file = tmp_path / "diagram.svg"
                input_file.write_text(payload, encoding="utf-8")

                proc = subprocess.run(
                    [
                        "npx",
                        "-p",
                        "@mermaid-js/mermaid-cli",
                        "mmdc",
                        "-i",
                        str(input_file),
                        "-o",
                        str(output_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if proc.returncode != 0 or not output_file.exists():
                    err = (proc.stderr or proc.stdout or "mermaid cli failed").strip()
                    return (
                        payload,
                        mo.plain_text(
                            f"Mermaid render failed via CLI:\n{err}\n\nRaw Mermaid:\n{payload}"
                        ),
                    )

                svg_text = output_file.read_text(encoding="utf-8")
                return payload, mo.Html(svg_text)

        def parse(self, text):
            match self.kind:
                case "mermaid":
                    payload = self._apply_init_header(
                        self._strip_mermaid_fences(self._to_text(text))
                    )
                    return self._render_svg_html(payload)
                case _:
                    return mo.plain_text(self._to_text(text))

    return (MarimoOutputParser,)


@app.cell
def _(ChatPromptTemplate, StrOutputParser, xai):
    gen_templ = ChatPromptTemplate.from_template("""
    You are generating a natural user query.
    Write a realistic request asking for a Mermaid diagram about: {topic}.

    Occasionally:
    - Emphasize chronological progression (to induce timelines/Gantt)
    - Emphasize branching decisions (to induce flowcharts)
    - Emphasize interactions between actors (to induce sequence diagrams)
    - Emphasize states or transitions (to induce state diagrams)

    Do not mention diagram types explicitly.
    Sound natural and don't always downright request to create mermaid diagrams.
    Output only the query.
    """)

    prompter = gen_templ | xai | StrOutputParser()
    return (prompter,)


@app.cell(column=1)
def _(ChatPromptTemplate, MarimoOutputParser, xai):
    templ_0 = ChatPromptTemplate.from_template(
        "Output ONLY valid Mermaid syntax for the query below.\n"
        "Baseline mode:\n"
        "- keep it simple and linear\n"
        "- use 4-7 nodes\n"
        "- avoid subgraphs, notes, and style directives\n"
        "{prompt}"
    )
    agent_0 = templ_0 | xai | MarimoOutputParser(kind="mermaid")
    return (agent_0,)


@app.cell
def _(ChatPromptTemplate, MarimoOutputParser, xai):
    templ_1 = ChatPromptTemplate.from_template("""
    Output ONLY valid Mermaid syntax for the query below.
    A good mermaid diagram would have:
    - use 8-12 nodes
    - include exactly one branch/decision
    - ensure clear start-to-end reasoning path
    - keep labels concise and domain-accurate
    - do not use style directives
    - use the right kind of mermaid diagram

    pick the perfect kind of mermaid diagram for the prompt, wehter a timeline or a gnatt or aflowchart or a mindmap or anything.
    {prompt}
    """)

    agent_1 = templ_1 | xai | MarimoOutputParser(kind="mermaid")
    return (agent_1,)


@app.cell
def _(ChatPromptTemplate, MarimoOutputParser, RunnableLambda, xai):
    templ_2 = ChatPromptTemplate.from_template("""
    Output ONLY valid Mermaid syntax for the query below.
    Keep complexity slightly above baseline:
    - include at least one branch/decision
    - keep labels concise and readable
    - use the right kind of mermaid hiagram
    - build the most relevant type of mermaid diagram for the  given context.

    {prompt}
    """)

    templ_2_refine = ChatPromptTemplate.from_template("""
    Refine the draft into valid Mermaid only.
    Requirements:
    - preserve the original request intent
    - ensure valid Mermaid syntax only (no markdown fences)
    - keep moderate complexity with at least one branch/decision

    Request:
    {request}

    Draft:
    {draft}
    """)

    draft_chain = templ_2 | xai
    agent_2 = (
        {
            "request": RunnableLambda(lambda x: x["prompt"]),
            "draft": draft_chain,
        }
        | templ_2_refine
        | xai
        | MarimoOutputParser(kind="mermaid")
    )
    return (agent_2,)


@app.cell
def _():
    return


@app.cell(column=2)
def _():
    topics = [
        "Reinforcement Learning",
        "Software Development Life Cycle",
        "Agentic AI systems and tool-augmented reasoning loops",
        "solutions engineering and cost tradeoffs",
        "AWS Cloud Platform",
        "Economic power shifts in thehtechnological landscape",
        "economic power shifts in the evolving AI landscape",
        "Astrophysics",
        "Narrative structure in Game of Thrones",
        "The narrative architectures in BBC Sherlock series"
    ]
    return (topics,)


@app.cell
def _(
    RateLimitError,
    agent_0,
    agent_1,
    agent_2,
    asyncio,
    i,
    prompter,
    reward_function,
    topics,
    verifier,
):
    import random
    import polars as pl
    import uuid
    from time import time

    sem = asyncio.Semaphore(4)

    async def pipeline():
        async with sem:
            prompt = await prompter.ainvoke(topic:=random.choice(topics))
            prompt_id = uuid.uuid4().hex[:12]

            async def _format_all(prompt, agent, agent_id):
                resp = await agent.ainvoke({"prompt": prompt})
                score = await verifier.score(prompt, resp[0])
                row_id = f"{prompt_id}-{agent_id}"
                return ({
                    "row_id": row_id,
                    "prompt_id": prompt_id,
                    "agent_id": agent_id,
                    "prompt": prompt,
                    "topic": topic,
                    "text": resp[0],
                    "mermaid": resp[1],
                    **score,
                    "reward": reward_function(score),
                })


            results = await asyncio.gather(
                _format_all(prompt, agent_0, 1),
                _format_all(prompt, agent_1, 2),
                _format_all(prompt, agent_2, 3),
            ) 

            return results

    async def generate_df(n=100):
        async def _try_w_backoff(f, retries=3):
            for _ in range(retries):
                try:
                    return await f()
                except RateLimitError:
                    await asyncio.sleep((2 ** i) + random.random())
            raise

        tasks = [ _try_w_backoff(pipeline, retries=3) for _ in range(n) ]

        nested = await asyncio.gather(*tasks)

        def _flatten(items):
            flat = []
            for item in items:
                if isinstance(item, list):
                    flat.extend(_flatten(item))
                else:
                    flat.append(item)
            return flat

        return _flatten(nested)

    return generate_df, pl


@app.cell
async def _(generate_df, pl):
    batch = await generate_df(n=5)
    dataframe = pl.DataFrame(batch)
    return (dataframe,)


@app.cell
def _(dataframe, pl):
    dataframe.select(pl.exclude("mermaid")).unnest("judge_breakdown")
    return


@app.cell
def _(dataframe, pl):
    dataframe.with_columns(
        pl.col('reward')
    )
    return


@app.cell
def _(dataframe, mo):
    items = [
        mo.vstack([
            mo.md(f"### Agent {agent_id}"),
            mo.md(f"**Prompt:** {prompt}"),
            mermaid,
            mo.md(f"**reward:** {reward}")
        ])
        for mermaid, prompt, agent_id, reward in zip(
            dataframe["mermaid"].to_list()[:20],
            dataframe["prompt"].to_list()[:20],
            dataframe["agent_id"].to_list()[:20],
            dataframe["reward"].to_list()[:20]
        )
    ]

    carousel = mo.carousel(items)
    carousel
    return


@app.cell
def _(mo):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    save_to_parquet = mo.ui.run_button(label="Save to parquet", kind="success")
    save_to_parquet
    return ZoneInfo, datetime, save_to_parquet


@app.cell
def _(Path, ZoneInfo, dataframe, datetime, mo, save_to_parquet):
    if save_to_parquet.value:
        data_dir = Path(__file__).resolve().parents[0] / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        pacific_time = datetime.now(ZoneInfo("America/Los_Angeles")).strftime(
            "%Y%m%d-%H%M%S-%Z"
        )
        out_path = data_dir / f"mab_mermaid-{pacific_time}.parquet"

        def _extract_mermaid_text(value):
            return value.text

        dataframe_to_save = dataframe.with_columns(
            dataframe["mermaid"].map_elements(_extract_mermaid_text).alias("mermaid")
        )
        dataframe_to_save.write_parquet(out_path)
        mo.output.replace(mo.md(f"saved to {out_path}"))
    return


@app.cell
async def _(agent_2):
    _resp = await agent_2.ainvoke({ "prompt": "can you explain the Blood Raven's influence over the events of Game of Thrones"})

    _resp[1]
    return


@app.cell
def _():
    return


@app.cell(column=3)
def _(
    BaseModel,
    ChatPromptTemplate,
    Field,
    Literal,
    Path,
    re,
    subprocess,
    tempfile,
    xai,
):
    from pydantic import PrivateAttr


    class JudgeMetrics(BaseModel):
        rationale: str = Field(
            description="A concise explanation (~30 words) justifying the scoring, highlighting logical strengths or gaps."
        )
        diagram_type_relevance: Literal[0, 1, 2, 3, 4, 5] = Field(
            description="Score 0-5 for whether the chosen Mermaid diagram type is appropriate for the user query and information structure."
        )
        entity_alignment: float = Field(
            ge=0.0,
            le=5.0,
            description="Score 0-5 on whether all actors, nodes, and entities from the prompt are represented without hallucinations."
        )
        relation_correctness: float = Field(
            ge=0.0,
            le=5.0,
            description="Score 0-5 for whether edges represent correct relationships, flow direction, and logical sequencing."
        )
        abstraction_quality: float = Field(
            ge=0.0,
            le=5.0,
            description="Score 0-5 for the right detail level—balancing descriptive labels with diagram readability."
        )
        structural_logic: float = Field(
            ge=0.0,
            le=5.0,
            description="Score 0-5 for technical best practices: use of subgraphs for separation of concerns and proper directional layout (TD/LR)."
        )
        chain_reasonability: float = Field(
            ge=0.0,
            le=5.0,
            description="Score 0-5 for how intuitively a human can follow the path from start to end state."
        )

    class MermaidValidator:
        FLOW_EDGE_RE = re.compile(r"(-->|---|==>|-.->|<--|<-->|\-\.->|--x|--o)")

        def normalize(self, mermaid_text):
            raw = str(mermaid_text).strip()
            if raw.startswith("```mermaid") and raw.endswith("```"):
                return raw[len("```mermaid") : -3].strip()
            if raw.startswith("```") and raw.endswith("```"):
                return raw[3:-3].strip()
            return raw

        def _diagram_type(self, text):
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                head = s.split()[0]
                if head in {"graph", "flowchart"}:
                    return "flowchart"
                if head in {
                    "sequenceDiagram",
                    "classDiagram",
                    "stateDiagram",
                    "erDiagram",
                    "journey",
                    "gantt",
                    "pie",
                    "quadrantChart",
                    "requirementDiagram",
                    "gitGraph",
                    "C4Context",
                    "C4Container",
                    "C4Component",
                    "C4Dynamic",
                    "C4Deployment",
                    "mindmap",
                    "timeline",
                    "zenuml",
                    "sankey-beta",
                    "xychart-beta",
                    "block-beta",
                    "packet-beta",
                    "kanban",
                    "architecture-beta",
                    "radar-beta",
                    "treemap-beta",
                }:
                    if head.startswith("C4"):
                        return "C4"
                    if head == "sankey-beta":
                        return "sankey"
                    return head
            return "flowchart"

        def _count_flowchart(self, text):
            entities = set()
            edges = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith(("%%", "style ", "classDef ", "linkStyle ", "subgraph ", "end")):
                    continue
                edge_hits = self.FLOW_EDGE_RE.findall(s)
                if edge_hits:
                    edges += len(edge_hits)
                    tokens = re.findall(r"[A-Za-z_][\w-]*", s)
                    for token in tokens:
                        if token not in {"graph", "flowchart", "subgraph", "end"}:
                            entities.add(token)
                else:
                    node_decl = re.match(r"^([A-Za-z_][\w-]*)\s*(?:\[|\(|\{)", s)
                    if node_decl:
                        entities.add(node_decl.group(1))
            return len(entities), edges

        def _count_sequence(self, text):
            participants = set()
            edges = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                decl = re.match(r'^(participant|actor)\s+("?[A-Za-z_][\w-]*"?)', s)
                if decl:
                    participants.add(decl.group(2).strip('"'))
                    alias = re.search(r"\sas\s+([A-Za-z_][\w-]*)$", s)
                    if alias:
                        participants.add(alias.group(1))
                    continue
                msg = re.match(
                    r'^("?[A-Za-z_][\w-]*"?)\s*(-{1,2}>>?|<<-->>|<<->>|--x|-x|--\)|-\)|-->|->|-->)\s*("?[A-Za-z_][\w-]*"?)',
                    s,
                )
                if msg:
                    participants.add(msg.group(1).strip('"'))
                    participants.add(msg.group(3).strip('"'))
                    edges += 1
            return len(participants), edges

        def _count_class(self, text):
            classes = set()
            edges = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                class_decl = re.match(r"^class\s+([A-Za-z_][\w-]*)", s)
                if class_decl:
                    classes.add(class_decl.group(1))
                rel = re.match(
                    r'^("?[A-Za-z_][\w-]*"?)\s*(<\|--|\*--|o--|--|..>|..\|>|\.\.)\s*("?[A-Za-z_][\w-]*"?)',
                    s,
                )
                if rel:
                    classes.add(rel.group(1).strip('"'))
                    classes.add(rel.group(3).strip('"'))
                    edges += 1
            return len(classes), edges

        def _count_er(self, text):
            entities = set()
            edges = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                rel = re.match(
                    r'^("?[A-Za-z_][\w-]*(?:\s+[A-Za-z_][\w-]*)?"?)\s+([|o}{]{1,2}--[|o}{]{1,2})\s+("?[A-Za-z_][\w-]*(?:\s+[A-Za-z_][\w-]*)?"?)',
                    s,
                )
                if rel:
                    entities.add(rel.group(1).strip('"'))
                    entities.add(rel.group(3).strip('"'))
                    edges += 1
                solo = re.match(r'^("?[A-Za-z_][\w-]*(?:\s+[A-Za-z_][\w-]*)?"?)\s*\{?', s)
                if solo and not s.startswith(("erDiagram", "}")):
                    entities.add(solo.group(1).strip('"'))
            return len(entities), edges

        def _count_state(self, text):
            states = set()
            edges = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("%%"):
                    continue
                rel = re.match(r"^([A-Za-z_][\w-*]+|\[\*\])\s*-->\s*([A-Za-z_][\w-*]+|\[\*\])", s)
                if rel:
                    states.add(rel.group(1))
                    states.add(rel.group(2))
                    edges += 1
                decl = re.match(r"^state\s+([A-Za-z_][\w-]*)", s)
                if decl:
                    states.add(decl.group(1))
            return len(states), edges

        def _count_journey(self, text):
            tasks = 0
            actors = set()
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith(("%%", "journey", "title ", "section ")):
                    continue
                parts = [p.strip() for p in s.split(":")]
                if len(parts) >= 2:
                    tasks += 1
                if len(parts) >= 3:
                    for actor in parts[2].split(","):
                        actor = actor.strip()
                        if actor:
                            actors.add(actor)
            return tasks + len(actors), max(tasks - 1, 0)

        def _count_gantt(self, text):
            tasks = 0
            deps = 0
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith(("%%", "gantt", "title ", "dateFormat ", "axisFormat ", "section ")):
                    continue
                if ":" in s:
                    tasks += 1
                    deps += len(re.findall(r"\bafter\s+[A-Za-z_][\w-]*", s))
            return tasks, deps

        def counts(self, mermaid_text):
            text = self.normalize(mermaid_text)
            kind = self._diagram_type(text)
            if kind == "flowchart":
                return self._count_flowchart(text)
            if kind == "sequenceDiagram":
                return self._count_sequence(text)
            if kind == "classDiagram":
                return self._count_class(text)
            if kind == "erDiagram":
                return self._count_er(text)
            if kind == "stateDiagram":
                return self._count_state(text)
            if kind == "journey":
                return self._count_journey(text)
            if kind == "gantt":
                return self._count_gantt(text)
            return self._count_flowchart(text)

        def verbosity(self, mermaid_text):
            node_count, edge_count = self.counts(mermaid_text)
            raw = float(node_count + 0.5 * edge_count)
            if raw <= 0.0:
                return 0.0
            return round(5.0 * raw / (raw + 10.0), 3)

    class Verifier(BaseModel):
        validator: MermaidValidator
        judge_llm: object
        available_diagram_types: list[str] = [
                "flowchart",
                "sequenceDiagram",
                "classDiagram",
                "stateDiagram",
                "erDiagram",
                "journey",
                "gantt",
                "pie",
                "quadrantChart",
                "requirementDiagram",
                "gitGraph",
                "C4",
                "mindmap",
                "timeline",
                "zenuml",
                "sankey",
                "xychart-beta",
                "block-beta",
                "packet-beta",
                "kanban",
                "architecture-beta",
                "radar-beta",
                "treemap-beta",
            ]
        _judge_prompt: object = PrivateAttr(default=None)

        model_config = {"arbitrary_types_allowed": True}

        def model_post_init(self, __context):
            self.judge_llm = self.judge_llm.with_structured_output(JudgeMetrics)
            self._judge_prompt = ChatPromptTemplate.from_template(
                "You are grading Mermaid output relevance.\n"
                "Score each metric from 0 to 5: diagram_type_relevance, entity_alignment, relation_correctness, abstraction_quality, structural_logic, chain_reasonability.\n"
                "Use strict type-fit scoring for diagram_type_relevance:\n"
                "- 5 exact/ideal type for the task intent\n"
                "- 4 strong fit but not best\n"
                "- 3 acceptable fit\n"
                "- 2 generic but suboptimal for the intent\n"
                "- 1 poor fit\n"
                "- 0 unusable type for the intent\n"
                "Keep rationale concise (~30 words).\n\n"
                "Official Mermaid diagram types to consider:\n{available_types}\n\n"
                "Detected/declared diagram type:\n{diagram_type}\n\n"
                "Query:\n{query}\n\n"
                "Mermaid:\n{mermaid}\n"
                "Be *extremely prudent* with your scoring."
            )

        def _ideal_types(self, query: str) -> set[str]:
            q = query.lower()
            ideals: set[str] = set()

            if any(k in q for k in {"timeline", "chronology", "roadmap", "history over time", "over time"}):
                ideals |= {"timeline", "gantt", "journey"}
            if any(k in q for k in {"sequence", "conversation", "interaction", "call flow", "message flow"}):
                ideals |= {"sequenceDiagram"}
            if any(k in q for k in {"state", "lifecycle", "transition"}):
                ideals |= {"stateDiagram"}
            if any(k in q for k in {"entity relationship", "database schema", "erd", "table relation"}):
                ideals |= {"erDiagram"}
            if any(k in q for k in {"class", "oop", "inheritance", "interface"}):
                ideals |= {"classDiagram"}
            if any(k in q for k in {"architecture", "system design", "components"}):
                ideals |= {"architecture-beta", "C4", "flowchart"}
            if any(k in q for k in {"mindmap", "brainstorm"}):
                ideals |= {"mindmap"}

            if not ideals:
                ideals = {"flowchart"}
            return ideals

        def _type_relevance_score(self, query: str, detected_type: str) -> int:
            ideals = self._ideal_types(query)
            if detected_type in ideals:
                return 5

            close_pairs = {
                ("timeline", "gantt"),
                ("gantt", "timeline"),
                ("journey", "timeline"),
                ("timeline", "journey"),
                ("architecture-beta", "flowchart"),
                ("flowchart", "architecture-beta"),
                ("C4", "flowchart"),
                ("flowchart", "C4"),
            }
            if any((detected_type, ideal) in close_pairs for ideal in ideals):
                return 4

            if detected_type == "flowchart" and "flowchart" not in ideals:
                return 2

            acceptable = {"flowchart", "mindmap", "journey"}
            if detected_type in acceptable:
                return 3

            return 1

        def _render_validity(self, mermaid_text):
            text = self.validator.normalize(mermaid_text)
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_dir_path = Path(tmp_dir)
                input_file = tmp_dir_path / "diagram.mmd"
                output_file = tmp_dir_path / "diagram.svg"
                input_file.write_text(text, encoding="utf-8")

                proc = subprocess.run(
                    [
                        "npx",
                        "-p",
                        "@mermaid-js/mermaid-cli",
                        "mmdc",
                        "-i",
                        str(input_file),
                        "-o",
                        str(output_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0:
                    return 0.0, (proc.stderr or proc.stdout or "mermaid cli failed").strip()
                if not output_file.exists():
                    return 0.0, "mermaid cli produced no render output"
                return 1.0, ""

        async def contextual_relevance(self, query, mermaid_text):
            mermaid_norm = self.validator.normalize(mermaid_text)
            detected_type = self.validator._diagram_type(mermaid_norm)
            payload = self._judge_prompt.format_messages(
                available_types=", ".join(self.available_diagram_types),
                diagram_type=detected_type,
                query=query,
                mermaid=mermaid_norm,
            )
            result = await self.judge_llm.ainvoke(payload)
            deterministic_type_score = float(self._type_relevance_score(query, detected_type))
            weighted = (
                0.20 * deterministic_type_score
                + 0.16 * float(result.entity_alignment)
                + 0.16 * float(result.relation_correctness)
                + 0.18 * float(result.abstraction_quality)
                + 0.18 * float(result.structural_logic)
                + 0.12 * float(result.chain_reasonability)
            )
            main_score = max(0.0, min(1.0, weighted / 5.0))
            judge_breakdown = {
                "diagram_type_relevance": deterministic_type_score,
                "detected_diagram_type": detected_type,
                "entity_alignment": float(result.entity_alignment),
                "relation_correctness": float(result.relation_correctness),
                "abstraction_quality": float(result.abstraction_quality),
                "structural_logic": float(result.structural_logic),
                "chain_reasonability": float(result.chain_reasonability),
            }
            return main_score, judge_breakdown, result.rationale

        async def score(self, query, mermaid_text):
            render_validity, render_error = self._render_validity(mermaid_text)
            if render_validity == 0.0:
                return {
                    "verbosity": self.validator.verbosity(mermaid_text),
                    "render_validity": 0.0,
                    "contextual_relevance": 0.0,
                    "judge_breakdown": {},
                    "rationale": "",
                    "render_error": render_error,
                }

            relevance_score, judge_breakdown, rationale = await self.contextual_relevance(
                query, mermaid_text
            )
            return {
                "verbosity": self.validator.verbosity(mermaid_text),
                "render_validity": render_validity,
                "contextual_relevance": relevance_score,
                "judge_breakdown": judge_breakdown,
                "rationale": rationale,
                "render_error": "",
            }

    verifier = Verifier(validator=MermaidValidator(), judge_llm=xai)
    return (verifier,)


@app.cell
def _():
    import math

    def reward_function(score_payload: dict) -> dict:
        jb = score_payload.get("judge_breakdown", {})
        render_validity = float(score_payload.get("render_validity", 0.0))
        contextual_relevance = float(score_payload.get("contextual_relevance", 0.0))
        verbosity = float(score_payload.get("verbosity", 0.0))

        judge_component = (
            jb.get("diagram_type_relevance", 0.0)
            + jb.get("entity_alignment", 0.0)
            + jb.get("relation_correctness", 0.0)
            + jb.get("abstraction_quality", 0.0)
            + jb.get("structural_logic", 0.0)
            + jb.get("chain_reasonability", 0.0)
        ) / 30.0

        # Asymmetric gaussian: harder penalty for over-complex diagrams
        left_width = 0.6
        right_width = 0.4
        width = left_width if verbosity <= 0.35 else right_width
        verbosity_component = math.exp(
            -0.5 * ((verbosity - 3.5) / width) ** 2
        )

        reward = render_validity * (
            0.65 * judge_component
            + 0.10 * contextual_relevance
            + 0.25 * verbosity_component
        )

        return round(float(reward), 4)

    return (reward_function,)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
