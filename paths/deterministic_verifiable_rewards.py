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
        np,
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
    Sound natural.
    Output only the query.
    """)

    prompter = gen_templ | xai | StrOutputParser()
    return (prompter,)


@app.cell(column=1)
def _(ChatPromptTemplate, MarimoOutputParser, xai):
    templ_0 = ChatPromptTemplate.from_template(
        """
    You are a Mermaid diagram generator.

    Task:
    - Read the user request carefully.
    - Choose the BEST Mermaid diagram type for the request intent.
    - Prefer the most expressive type for the request (not the most generic one).
    - If multiple types could work, choose the one that communicates the idea best.

    Requirements:
    - Output ONLY valid Mermaid syntax
    - No markdown fences
    - Keep it simple and readable
    - Use ~4-8 nodes/elements unless the request clearly needs more
    - Concise labels
    - Avoid style directives unless absolutely necessary

    User request:
    {prompt}
    """
    )
    agent_0 = templ_0 | xai | MarimoOutputParser(kind="mermaid")
    return (agent_0,)


@app.cell
def _(ChatPromptTemplate, MarimoOutputParser, xai):
    available_mermaid_types = [
        "flowchart",
        "sequenceDiagram",
        "classDiagram",
        "erDiagram",
        "journey",
        "gantt",
        "pie",
        "mindmap",
        "timeline",
        "requirementDiagram",
    ]

    templ_1 = ChatPromptTemplate.from_template(
        """
    <mermaid_generation_task>
      <role>You are an expert Mermaid diagram generator.</role>
      <objective>
    Generate the best Mermaid diagram for the user request by choosing the most suitable Mermaid diagram type.
    Prefer the strongest communication fit, not the most generic diagram.
      </objective>
      <available_mermaid_types>
    {available_mermaid_types}
      </available_mermaid_types>
      <requirements>
    <requirement>Output ONLY valid Mermaid syntax</requirement>
    <requirement>No markdown fences</requirement>
    <requirement>Use the right Mermaid diagram type for the request intent</requirement>
    <requirement>Use 8-12 nodes/elements when appropriate, but prioritize readability</requirement>
    <requirement>Include clear structure and concise labels</requirement>
    <requirement>Avoid style directives unless necessary</requirement>
    <requirement>Do not hallucinate entities or relationships not implied by the request</requirement>
      </requirements>
      <selection_policy>
    <rule>Consider at least two candidate diagram types internally before choosing</rule>
    <rule>Choose the type that best matches the information shape (timeline, interaction, state, hierarchy, architecture, etc.)</rule>
    <rule>If flowchart is acceptable but a more specific type is better, choose the more specific type</rule>
      </selection_policy>
      <user_request>{prompt}</user_request>
    </mermaid_generation_task>
    """
    )

    agent_1 = (
        templ_1.partial(
            available_mermaid_types="\n".join(
                f"    <type>{diagram_type}</type>" for diagram_type in available_mermaid_types
            )
        )
        | xai
        | MarimoOutputParser(kind="mermaid")
    )
    return agent_1, available_mermaid_types


@app.cell
def _(
    ChatPromptTemplate,
    MarimoOutputParser,
    RunnableLambda,
    StrOutputParser,
    agent_0,
    agent_1,
    asyncio,
    available_mermaid_types,
    xai,
):
    decomposer_prompt = ChatPromptTemplate.from_template(
        """
    You are node A in a Mermaid generation system.
    Decompose the user request so downstream generators can choose better diagram structure and type.

    Available Mermaid types:
    {available_mermaid_types}

    Return XML ONLY:
    <decomposition>
      <intent_summary>...</intent_summary>
      <information_shape>timeline|interaction|state|hierarchy|architecture|workflow|comparison|other</information_shape>
      <key_concepts>
        <concept>...</concept>
      </key_concepts>
      <must_include_entities>
        <entity>...</entity>
      </must_include_entities>
      <must_include_relations>
        <relation>...</relation>
      </must_include_relations>
      <diagram_taste>
        <preferred_type>...</preferred_type>
        <backup_type>...</backup_type>
        <why>...</why>
      </diagram_taste>
      <structure_guidance>
        <parallelism>low</parallelism>
        <main_path>prefer a single main path with at most one meaningful branch</main_path>
        <compactness>favor compact / vertical structure</compactness>
        <label_style>short labels (2-4 words)</label_style>
        <target_nodes>4-7 unless request explicitly needs more</target_nodes>
      </structure_guidance>
    </decomposition>

    User request:
    {prompt}
    """
    )

    selector_prompt = ChatPromptTemplate.from_template(
        """
    You are node D in a Mermaid generation system.
    Compare two Mermaid candidates and output the better one.

    Selection criteria (in order):
    1. Better diagram type fit for the request intent ("taste" / communicative fit)
    2. Readability and compactness
    3. Fewer unnecessary parallel branches/nodes
    4. Semantic completeness
    5. Mermaid validity likelihood

    If both are good, choose the one with cleaner structure and fewer parallel nodes.
    If the chosen candidate has minor Mermaid syntax issues, repair them conservatively.
    Do not change meaning unless required for syntax validity.

    Output ONLY the selected Mermaid syntax (no markdown, no explanation).

    Request:
    {request}

    Decomposition XML (from node A):
    {decomposition_xml}

    Candidate B (Agent 0):
    {candidate_b}

    Candidate C (Agent 1):
    {candidate_c}
    """
    )

    parser = MarimoOutputParser(kind="mermaid")
    text_parser = StrOutputParser()

    async def _agentic_mermaid(payload):
        request = payload["prompt"]
        type_list = "\n".join(f"- {t}" for t in available_mermaid_types)

        decomposer_chain = decomposer_prompt | xai | text_parser
        selector_chain = selector_prompt | xai | text_parser

        decomposition_xml = await decomposer_chain.ainvoke(
            {"prompt": request, "available_mermaid_types": type_list}
        )

        enriched_prompt = (
            "Generate a Mermaid diagram for the request below.\n"
            "Use the decomposition XML as internal guidance for concept coverage, type taste, and compact structure.\n"
            "Prioritize a single main path and low parallelism.\n\n"
            f"Original request:\n{request}\n\n"
            f"Decomposition XML:\n{decomposition_xml}"
        )

        candidate_b_task = agent_0.ainvoke({"prompt": enriched_prompt})
        candidate_c_task = agent_1.ainvoke({"prompt": enriched_prompt})
        candidate_b_resp, candidate_c_resp = await asyncio.gather(
            candidate_b_task, candidate_c_task
        )
        candidate_b = candidate_b_resp[0]
        candidate_c = candidate_c_resp[0]

        final_mermaid = await selector_chain.ainvoke(
            {
                "request": request,
                "decomposition_xml": decomposition_xml,
                "candidate_b": candidate_b,
                "candidate_c": candidate_c,
            }
        )

        return parser.parse(final_mermaid)

    agent_2 = RunnableLambda(_agentic_mermaid)
    return (agent_2,)


@app.cell
def _(MarimoOutputParser, agent_0, agent_1, agent_2, mo):
    # draw mermaids in carousel
    mermaid_renderer = MarimoOutputParser(kind="mermaid")

    def _graph_mermaid(runnable):
        try:
            graph = runnable.get_graph()
            if hasattr(graph, "draw_mermaid"):
                return graph.draw_mermaid(), ""
            return "", "Graph object does not expose draw_mermaid()"
        except Exception as e:
            return "", f"Could not draw graph: {e}"

    items = []
    for label, runnable, note in [
        ("Agent 1 LCEL", agent_0, "Simple generator chain."),
        ("Agent 2 LCEL", agent_1, "XML-formatted prompt, direct Mermaid output."),
        (
            "Agent 3 LCEL",
            agent_2,
            "Agentic pipeline is wrapped in RunnableLambda, so this graph may appear as a single opaque node.",
        ),
    ]:
        mermaid_text, err = _graph_mermaid(runnable)
        body = []
        if mermaid_text:
            try:
                body.append(mermaid_renderer.parse(mermaid_text)[1])
            except Exception as render_err:
                body.append(mo.md(f"Render failed: `{render_err}`"))
                body.append(mo.plain_text(mermaid_text))
        else:
            body.append(mo.md(f"Unable to draw Mermaid graph: `{err}`"))

        body.append(mo.md(f"_{note}_"))
        if mermaid_text:
            body.append(mo.plain_text(mermaid_text))

        items.append(
            mo.vstack(
                [
                    mo.md(f"### {label}"),
                    *body,
                ]
            )
        )

    mo.carousel(items)
    return


@app.cell
def _(mo):
    prompt_1 = mo.ui.text_area(
        placeholder="Ask to generate a Mermaid diagram...",
        rows=2,
        full_width=True,
    )
    prompt_2 = mo.ui.text_area(
        placeholder="Ask to generate a Mermaid diagram...",
        rows=2,
        full_width=True,
    )
    prompt_3 = mo.ui.text_area(
        placeholder="Ask to generate a Mermaid diagram...",
        rows=2,
        full_width=True,
    )

    run_1 = mo.ui.run_button(label="Generate SVG", kind="success")
    run_2 = mo.ui.run_button(label="Generate SVG", kind="success")
    run_3 = mo.ui.run_button(label="Generate SVG", kind="success")
    return prompt_1, prompt_2, prompt_3, run_1, run_2, run_3


@app.cell
async def _(
    agent_0,
    agent_1,
    agent_2,
    mo,
    prompt_1,
    prompt_2,
    prompt_3,
    run_1,
    run_2,
    run_3,
):
    output_1 = mo.md("")
    output_2 = mo.md("")
    output_3 = mo.md("")

    resp_1, resp_2, resp_3 = None, None, None

    if run_1.value:
        if prompt_1.value.strip():
            resp_1 = await agent_0.ainvoke({"prompt": prompt_1.value.strip()})
            output_1 = resp_1[1]
        else:
            output_1 = mo.md("Please enter a prompt for Agent 1.")

    if run_2.value:
        if prompt_2.value.strip():
            resp_2 = await agent_1.ainvoke({"prompt": prompt_2.value.strip()})
            output_2 = resp_2[1]
        else:
            output_2 = mo.md("Please enter a prompt for Agent 2.")

    if run_3.value:
        if prompt_3.value.strip():
            resp_3 = await agent_2.ainvoke({"prompt": prompt_3.value.strip()})
            output_3 = resp_3[1]
        else:
            output_3 = mo.md("Please enter a prompt for Agent 3.")

    tabs = mo.ui.tabs(
        {
            "Agent 1": mo.vstack(
                [
                    mo.md(
                        "### Agent 1\nBaseline agent focused on short, simple, linear diagrams."
                    ),
                    prompt_1,
                    run_1,
                    output_1,
                ]
            ),
            "Agent 2": mo.vstack(
                [
                    mo.md(
                        "### Agent 2\nBalanced agent that prefers moderate complexity and one clear branching decision."
                    ),
                    prompt_2,
                    run_2,
                    output_2,
                ]
            ),
            "Agent 3": mo.vstack(
                [
                    mo.md(
                        "### Agent 3\nRefinement agent that drafts then improves structure while preserving intent."
                    ),
                    prompt_3,
                    run_3,
                    output_3,
                ]
            ),
        }
    )
    tabs
    return (resp_2,)


@app.cell
def _(resp_2):
    resp_2
    return


@app.cell
def _():
    return


@app.cell(column=2)
def _():
    topics = [
        "Reinforcement Learning",
        "Software Development Life Cycle",
        "AWS Cloud Platform",
        "World economics",
        "famous Tech stories",
        "changing moats in the evolving AI landscape",
        "Astrophysics",
        "Game of Thrones",
        "BBC Sherlock series"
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

    async def pipeline(prompt=None, prompt_id=None):
        async with sem:
            if prompt is None and prompt_id is None:
                prompt = await prompter.ainvoke(random.choice(topics))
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

    async def generate_df(n=100, prompt_pair=None):
        async def _try_w_backoff(f, *args, retries=3, **kwargs):
            for _ in range(retries):
                try:
                    return await f(*args, **kwargs)
                except RateLimitError:
                    await asyncio.sleep((2 ** i) + random.random())
            raise

        if prompt_pair is None:
            tasks = [ _try_w_backoff(pipeline, retries=3) for _ in range(n) ]
        else:
            tasks = [
                _try_w_backoff(pipeline, retries=3, prompt=prompt, prompt_id=prompt_id)
                for prompt, prompt_id in prompt_pair
            ]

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
def _(mo):
    num = mo.ui.number(label="size")
    reuse_saved_prompts = mo.ui.checkbox(
        label="reuse prompts from parquet (skip prompt generator llm)",
        value=True,
    )
    reuse_prompt_count = mo.ui.number(label="saved prompts to reuse", value=5)
    create_run = mo.ui.run_button(label="start generation", kind="success")
    mo.vstack(
        [
            mo.hstack([num, create_run]),
            mo.hstack([reuse_saved_prompts, reuse_prompt_count]),
        ]
    )
    return create_run, num, reuse_prompt_count, reuse_saved_prompts


@app.cell
def _(df_combined, mo, pl, reuse_prompt_count, reuse_saved_prompts):
    saved_prompt_pairs = []
    saved_prompt_summary = mo.md("Saved prompt reuse is off.")

    if reuse_saved_prompts.value:
        if df_combined.is_empty() or "prompt" not in df_combined.columns:
            saved_prompt_summary = mo.md("No saved prompts available in parquet files.")
        else:
            prompt_cols = ["prompt"]
            if "prompt_id" in df_combined.columns:
                prompt_cols.append("prompt_id")

            prompt_pool = (
                df_combined
                .select(prompt_cols)
                .drop_nulls(["prompt"])
                .unique(subset=["prompt"], maintain_order=True)
            )

            if "prompt_id" not in prompt_pool.columns:
                prompt_pool = prompt_pool.with_row_count("row_idx").with_columns(
                    pl.format("reused-{0}", pl.col("row_idx")).alias("prompt_id")
                ).drop("row_idx")

            take_n = int(reuse_prompt_count.value or 0)
            if take_n < 0:
                take_n = 0

            selected_prompts = prompt_pool.head(take_n)
            saved_prompt_pairs = list(
                zip(
                    selected_prompts["prompt"].to_list(),
                    selected_prompts["prompt_id"].to_list(),
                )
            )
            saved_prompt_summary = mo.vstack(
                [
                    mo.md(
                        f"Reusing **{len(saved_prompt_pairs)}** saved prompts from parquet (`df_combined`)."
                    ),
                    selected_prompts.select(["prompt_id", "prompt"]),
                ]
            )

    saved_prompt_summary
    return (saved_prompt_pairs,)


@app.cell
async def _(
    create_run,
    generate_df,
    num,
    pl,
    reuse_saved_prompts,
    saved_prompt_pairs,
):
    dataframe = None

    if create_run.value:
        if reuse_saved_prompts.value and len(saved_prompt_pairs) > 0:
            batch = await generate_df(prompt_pair=saved_prompt_pairs)
        else:
            batch = await generate_df(n=int(num.value or 0))
        dataframe = pl.DataFrame(batch)
    return (dataframe,)


@app.cell
def _(mo):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    save_to_parquet = mo.ui.run_button(label="Save to parquet", kind="success")
    save_to_parquet
    return ZoneInfo, datetime, save_to_parquet


@app.cell
def _(Path):
    data_dir = Path(__file__).resolve().parents[0] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return (data_dir,)


@app.cell
def _(ZoneInfo, data_dir, dataframe, datetime, html, re, save_to_parquet):
    if save_to_parquet.value and dataframe is not None:
        pacific_time = datetime.now(ZoneInfo("America/Los_Angeles")).strftime(
            "%Y%m%d-%H%M%S-%Z"
        )
        out_path = data_dir / f"mab_mermaid-{pacific_time}-v0.0.2.parquet"

        def _extract_mermaid_text(value):
            if isinstance(value, str):
                return value

            for attr in ("text", "value", "html"):
                candidate = getattr(value, attr, None)
                if isinstance(candidate, str):
                    return candidate
                if callable(candidate):
                    try:
                        resolved = candidate()
                        if isinstance(resolved, str):
                            return resolved
                    except Exception:
                        pass

            rendered = str(value)
            match = re.search(r"(<svg\\b[\\s\\S]*?</svg>)", rendered, flags=re.IGNORECASE)
            if match:
                return html.unescape(match.group(1))
            return rendered

        dataframe_to_save = dataframe.with_columns(
            dataframe["mermaid"].map_elements(_extract_mermaid_text).alias("mermaid")
        )
        dataframe_to_save.write_parquet(out_path)
    return


@app.cell
def _():
    return


@app.cell(column=3)
def _(dataframe, mo, pl):
    mo.output.replace(mo.md("### no file loaded yet"))
    if dataframe is not None:
        mo.output.replace(
            dataframe.select(pl.all().exclude("mermaid"))
        )
    return


@app.cell
def _(data_dir, pl):
    parquet_files = sorted(data_dir.glob("*.parquet"))

    if parquet_files:
        frames = [pl.read_parquet(path) for path in parquet_files]
        df_combined = pl.concat(frames, how="diagonal_relaxed")
    else:
        df_combined = pl.DataFrame()
    return (df_combined,)


@app.cell
def _(data_dir, pl):
    parquet_files_v2 = sorted(data_dir.glob("*2.parquet"))

    if parquet_files_v2:
        frames_ = [pl.read_parquet(path) for path in parquet_files_v2]
        df_combined_v2 = pl.concat(frames_, how="diagonal_relaxed")
    else:
        df_combined_v2 = pl.DataFrame()
    return (df_combined_v2,)


@app.cell
def _(df_combined):
    df_combined
    return


@app.cell
def _(df_combined):
    df_combined.select(["prompt_id", "agent_id", "topic", "verbosity", "render_validity", "contextual_relevance", "judge_breakdown", "reward"]).unnest("judge_breakdown")
    return


@app.cell
def _(df_combined, go, mo, pl):
    if df_combined.is_empty():
        mo.output.replace(mo.md("No parquet rows found in `paths/data` yet."))


    base_cols = ["prompt_id", "agent_id", "reward", "render_validity", "contextual_relevance"]
    cols_present = [c for c in base_cols if c in df_combined.columns]
    base_df = df_combined.select(cols_present)

    reward_df = (
        base_df.select(["agent_id", "reward"])
        .drop_nulls()
        .sort("agent_id")
    )
    reward_fig = go.Figure()
    for agent in reward_df["agent_id"].unique().to_list():
        agent_rewards = reward_df.filter(pl.col("agent_id") == agent)["reward"].to_list()
        reward_fig.add_trace(
            go.Box(
                y=agent_rewards,
                name=f"Agent {agent}",
                boxpoints="outliers",
                jitter=0.25,
                pointpos=-1.6,
            )
        )
    reward_fig.update_layout(
        title="Reward distribution by agent",
        yaxis_title="reward",
        template="plotly_white",
    )

    win_fig = go.Figure()
    if {"prompt_id", "agent_id", "reward"}.issubset(set(base_df.columns)):
        prompt_max = base_df.group_by("prompt_id").agg(pl.max("reward").alias("max_reward"))
        agent_perf = (
            base_df.join(prompt_max, on="prompt_id", how="left")
            .with_columns((pl.col("reward") == pl.col("max_reward")).cast(pl.Int8).alias("is_win"))
            .group_by("agent_id")
            .agg(
                pl.mean("reward").alias("avg_reward"),
                pl.mean("is_win").alias("win_rate"),
                pl.len().alias("samples"),
            )
            .sort("agent_id")
        )
        win_fig.add_trace(
            go.Scatter(
                x=agent_perf["avg_reward"].to_list(),
                y=agent_perf["win_rate"].to_list(),
                mode="markers+text",
                text=[f"A{a}" for a in agent_perf["agent_id"].to_list()],
                textposition="top center",
                marker={
                    "size": [12 + 52 * wr for wr in agent_perf["win_rate"].to_list()],
                    "color": agent_perf["win_rate"].to_list(),
                    "colorscale": "Viridis",
                    "showscale": True,
                    "colorbar": {"title": "win_rate"},
                    "line": {"width": 1, "color": "#1f2937"},
                },
                hovertemplate=(
                    "avg_reward=%{x:.4f}<br>"
                    "win_rate=%{y:.2%}<br>"
                    "bubble(win_rate)=%{marker.color:.2%}<extra></extra>"
                ),
            )
        )
        win_fig.update_layout(
            title="Agent quality frontier: avg reward vs win-rate",
            xaxis_title="average reward",
            yaxis_title="win-rate (fraction of prompt-level wins)",
            template="plotly_white",
        )

    corr_fig = go.Figure()
    judge_cols = [
        "diagram_type_relevance",
        "entity_alignment",
        "relation_correctness",
        "abstraction_quality",
        "structural_logic",
        "chain_reasonability",
        "contextual_relevance",
        "reward",
    ]
    corr_source = df_combined
    if "judge_breakdown" in df_combined.columns:
        corr_source = df_combined.unnest("judge_breakdown")
    corr_cols = [c for c in judge_cols if c in corr_source.columns]
    if len(corr_cols) >= 2:
        corr_pdf = corr_source.select(corr_cols).drop_nulls().to_pandas()
        corr_mat = corr_pdf.corr(numeric_only=True)
        corr_fig.add_trace(
            go.Heatmap(
                z=corr_mat.values,
                x=corr_mat.columns.tolist(),
                y=corr_mat.index.tolist(),
                zmin=-1,
                zmax=1,
                colorscale="RdBu",
                reversescale=True,
                colorbar={"title": "corr"},
            )
        )
        corr_fig.update_layout(
            title="Correlation heatmap: judge metrics vs reward",
            width=980,
            height=720,
            margin={"l": 120, "r": 40, "t": 70, "b": 120},
            template="plotly_white",
        )
        corr_fig.update_xaxes(tickangle=-35, automargin=True)
        corr_fig.update_yaxes(automargin=True, scaleanchor="x", scaleratio=1)

    mo.vstack([reward_fig, win_fig, corr_fig])
    return


@app.cell
def _():
    return


@app.cell(column=4)
def _(df_combined):
    # tests on updated prompts
    df_combined
    return


@app.cell
def _(df_combined_v2):
    df_combined_v2
    return


@app.cell
def _(mo):
    save_contrastive_svgs = mo.ui.run_button(
        label="Save contrastive study plots as SVG",
        kind="success",
    )
    save_contrastive_svgs
    return (save_contrastive_svgs,)


@app.cell
def _(df_combined_v2, go, mo, pl):
    if df_combined_v2.is_empty():
        mo.output.replace(mo.md("No parquet rows found in `paths/data` for v2 yet."))

    _base_cols = ["prompt_id", "agent_id", "reward", "render_validity", "contextual_relevance"]
    _cols_present = [c for c in _base_cols if c in df_combined_v2.columns]
    _base_df = df_combined_v2.select(_cols_present)

    _reward_df = (
        _base_df.select(["agent_id", "reward"])
        .drop_nulls()
        .sort("agent_id")
    )
    _reward_fig = go.Figure()
    for _agent in _reward_df["agent_id"].unique().to_list():
        _agent_rewards = _reward_df.filter(pl.col("agent_id") == _agent)["reward"].to_list()
        _reward_fig.add_trace(
            go.Box(
                y=_agent_rewards,
                name=f"Agent {_agent}",
                boxpoints="outliers",
                jitter=0.25,
                pointpos=-1.6,
            )
        )
    _reward_fig.update_layout(
        title="Reward distribution by agent (v2)",
        yaxis_title="reward",
        template="plotly_white",
    )

    _win_fig = go.Figure()
    if {"prompt_id", "agent_id", "reward"}.issubset(set(_base_df.columns)):
        _prompt_max = _base_df.group_by("prompt_id").agg(pl.max("reward").alias("max_reward"))
        _agent_perf = (
            _base_df.join(_prompt_max, on="prompt_id", how="left")
            .with_columns((pl.col("reward") == pl.col("max_reward")).cast(pl.Int8).alias("is_win"))
            .group_by("agent_id")
            .agg(
                pl.mean("reward").alias("avg_reward"),
                pl.mean("is_win").alias("win_rate"),
                pl.len().alias("samples"),
            )
            .sort("agent_id")
        )
        _win_fig.add_trace(
            go.Scatter(
                x=_agent_perf["avg_reward"].to_list(),
                y=_agent_perf["win_rate"].to_list(),
                mode="markers+text",
                text=[f"A{a}" for a in _agent_perf["agent_id"].to_list()],
                textposition="top center",
                marker={
                    "size": [12 + 52 * wr for wr in _agent_perf["win_rate"].to_list()],
                    "color": _agent_perf["win_rate"].to_list(),
                    "colorscale": "Viridis",
                    "showscale": True,
                    "colorbar": {"title": "win_rate"},
                    "line": {"width": 1, "color": "#1f2937"},
                },
                hovertemplate=(
                    "avg_reward=%{x:.4f}<br>"
                    "win_rate=%{y:.2%}<br>"
                    "bubble(win_rate)=%{marker.color:.2%}<extra></extra>"
                ),
            )
        )
        _win_fig.update_layout(
            title="Agent quality frontier: avg reward vs win-rate (v2)",
            xaxis_title="average reward",
            yaxis_title="win-rate (fraction of prompt-level wins)",
            template="plotly_white",
        )

    _corr_fig = go.Figure()
    _judge_cols = [
        "diagram_type_relevance",
        "entity_alignment",
        "relation_correctness",
        "abstraction_quality",
        "structural_logic",
        "chain_reasonability",
        "contextual_relevance",
        "reward",
    ]
    _corr_source = df_combined_v2
    if "judge_breakdown" in df_combined_v2.columns:
        _corr_source = df_combined_v2.unnest("judge_breakdown")
    _corr_cols = [c for c in _judge_cols if c in _corr_source.columns]
    if len(_corr_cols) >= 2:
        _corr_pdf = _corr_source.select(_corr_cols).drop_nulls().to_pandas()
        _corr_mat = _corr_pdf.corr(numeric_only=True)
        _corr_fig.add_trace(
            go.Heatmap(
                z=_corr_mat.values,
                x=_corr_mat.columns.tolist(),
                y=_corr_mat.index.tolist(),
                zmin=-1,
                zmax=1,
                colorscale="RdBu",
                reversescale=True,
                colorbar={"title": "corr"},
            )
        )
        _corr_fig.update_layout(
            title="Correlation heatmap: judge metrics vs reward (v2)",
            width=980,
            height=720,
            margin={"l": 120, "r": 40, "t": 70, "b": 120},
            template="plotly_white",
        )
        _corr_fig.update_xaxes(tickangle=-35, automargin=True)
        _corr_fig.update_yaxes(automargin=True, scaleanchor="x", scaleratio=1)

    mo.vstack([_reward_fig, _win_fig, _corr_fig])
    return


@app.cell
def _(Path, df_combined, df_combined_v2, go, mo, pl, save_contrastive_svgs):
    _datasets = [("v1", df_combined), ("v2", df_combined_v2)]
    _agent_palette = {0: "#2563eb", 1: "#dc2626", 2: "#16a34a"}
    _iter_dash = {"v1": "solid", "v2": "dash"}

    _rolling_reward_fig = go.Figure()
    for _label, _df in _datasets:
        if _df.is_empty() or not {"agent_id", "reward"}.issubset(set(_df.columns)):
            continue

        _reward_source = (
            _df.select(["agent_id", "reward"])
            .drop_nulls()
            .with_row_count("_row_idx")
            .sort(["agent_id", "_row_idx"])
        )

        for _agent in _reward_source["agent_id"].unique().to_list():
            _agent_rewards = (
                _reward_source
                .filter(pl.col("agent_id") == _agent)["reward"]
                .to_list()
            )
            _rolling = []
            _window = 12
            for _i in range(len(_agent_rewards)):
                _start = 0 if _i < _window - 1 else _i - _window + 1
                _segment = _agent_rewards[_start : _i + 1]
                _rolling.append(sum(_segment) / len(_segment))

            _rolling_reward_fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(_agent_rewards) + 1)),
                    y=_rolling,
                    mode="lines",
                    name=f"A{_agent} {_label}",
                    line={
                        "color": _agent_palette.get(_agent, "#4b5563"),
                        "dash": _iter_dash.get(_label, "solid"),
                        "width": 2,
                    },
                    hovertemplate=(
                        "agent="
                        + str(_agent)
                        + "<br>iter="
                        + _label
                        + "<br>sample=%{x}<br>rolling_reward=%{y:.4f}<extra></extra>"
                    ),
                )
            )
    _rolling_reward_fig.update_layout(
        title="Rolling reward trend by agent (v1 vs v2)",
        xaxis_title="sample index within agent",
        yaxis_title="rolling mean reward (window=12)",
        template="plotly_white",
        legend_title="agent / iteration",
    )

    _summary_rows = []
    for _label, _df in _datasets:
        if _df.is_empty():
            continue

        if {"agent_id", "reward"}.issubset(set(_df.columns)):
            _base = _df.select(["agent_id", "reward"]).drop_nulls()
            _agg = (
                _base.group_by("agent_id")
                .agg(
                    pl.mean("reward").alias("avg_reward"),
                    pl.std("reward").alias("reward_std"),
                    pl.len().alias("samples"),
                )
                .sort("agent_id")
            )
            for _row in _agg.to_dicts():
                _row["iteration"] = _label
                _row["win_rate"] = None
                _summary_rows.append(_row)

        if {"prompt_id", "agent_id", "reward"}.issubset(set(_df.columns)):
            _base_win = _df.select(["prompt_id", "agent_id", "reward"]).drop_nulls()
            _prompt_max = _base_win.group_by("prompt_id").agg(pl.max("reward").alias("max_reward"))
            _wins = (
                _base_win.join(_prompt_max, on="prompt_id", how="left")
                .with_columns((pl.col("reward") == pl.col("max_reward")).cast(pl.Int8).alias("is_win"))
                .group_by("agent_id")
                .agg(pl.mean("is_win").alias("win_rate"))
                .sort("agent_id")
            )
            _win_map = {r["agent_id"]: r["win_rate"] for r in _wins.to_dicts()}
            for _row in _summary_rows:
                if _row.get("iteration") == _label and _row["agent_id"] in _win_map:
                    _row["win_rate"] = _win_map[_row["agent_id"]]

    _summary_df = pl.DataFrame(_summary_rows) if _summary_rows else pl.DataFrame()
    _agents_sorted = []
    if not _summary_df.is_empty() and "agent_id" in _summary_df.columns:
        _agents_sorted = sorted(_summary_df["agent_id"].unique().to_list())

    _avg_reward_fig = go.Figure()
    _win_rate_fig = go.Figure()
    for _label in ["v1", "v2"]:
        if _summary_df.is_empty():
            continue
        _slice = _summary_df.filter(pl.col("iteration") == _label)
        _avg_map = {r["agent_id"]: r.get("avg_reward") for r in _slice.to_dicts()}
        _win_map = {r["agent_id"]: r.get("win_rate") for r in _slice.to_dicts()}
        _sample_map = {r["agent_id"]: r.get("samples") for r in _slice.to_dicts()}
        _avg_reward_fig.add_trace(
            go.Bar(
                x=[f"A{_a}" for _a in _agents_sorted],
                y=[_avg_map.get(_a) for _a in _agents_sorted],
                name=_label,
                text=[_sample_map.get(_a) for _a in _agents_sorted],
                texttemplate="n=%{text}",
                textposition="outside",
                hovertemplate="agent=%{x}<br>iter="
                + _label
                + "<br>avg_reward=%{y:.4f}<extra></extra>",
            )
        )
        _win_rate_fig.add_trace(
            go.Bar(
                x=[f"A{_a}" for _a in _agents_sorted],
                y=[_win_map.get(_a) for _a in _agents_sorted],
                name=_label,
                hovertemplate="agent=%{x}<br>iter="
                + _label
                + "<br>win_rate=%{y:.2%}<extra></extra>",
            )
        )
    _avg_reward_fig.update_layout(
        title="Average reward by agent (v1 vs v2)",
        barmode="group",
        yaxis_title="avg reward",
        template="plotly_white",
    )
    _win_rate_fig.update_layout(
        title="Prompt-level win rate by agent (v1 vs v2)",
        barmode="group",
        yaxis_title="win rate",
        yaxis={"tickformat": ".0%"},
        template="plotly_white",
    )

    _judge_metrics = [
        "diagram_type_relevance",
        "entity_alignment",
        "relation_correctness",
        "abstraction_quality",
        "structural_logic",
        "chain_reasonability",
        "contextual_relevance",
    ]
    _judge_agent_means = {}
    for _label, _df in _datasets:
        if _df.is_empty() or "agent_id" not in _df.columns:
            continue
        _source = _df
        if "judge_breakdown" in _df.columns:
            _source = _df.unnest("judge_breakdown")
        _cols = ["agent_id"] + [c for c in _judge_metrics if c in _source.columns]
        if len(_cols) < 2:
            continue
        _agg = _source.select(_cols).drop_nulls().group_by("agent_id").agg(
            [pl.mean(_c).alias(_c) for _c in _cols if _c != "agent_id"]
        )
        _judge_agent_means[_label] = {
            _r["agent_id"]: _r for _r in _agg.sort("agent_id").to_dicts()
        }

    _delta_heatmap_fig = go.Figure()
    _heat_agents = sorted(
        set(_judge_agent_means.get("v1", {}).keys()) | set(_judge_agent_means.get("v2", {}).keys())
    )
    _heat_metrics = [
        _m
        for _m in _judge_metrics
        if any(
            _m in _judge_agent_means.get(_label, {}).get(_a, {})
            for _label in ["v1", "v2"]
            for _a in _heat_agents
        )
    ]
    if _heat_agents and _heat_metrics:
        _z = []
        for _a in _heat_agents:
            _row = []
            for _m in _heat_metrics:
                _v1 = _judge_agent_means.get("v1", {}).get(_a, {}).get(_m)
                _v2 = _judge_agent_means.get("v2", {}).get(_a, {}).get(_m)
                _row.append(None if (_v1 is None or _v2 is None) else float(_v2) - float(_v1))
            _z.append(_row)
        _delta_heatmap_fig.add_trace(
            go.Heatmap(
                z=_z,
                x=_heat_metrics,
                y=[f"A{_a}" for _a in _heat_agents],
                colorscale="RdBu",
                zmid=0,
                colorbar={"title": "v2 - v1"},
                hovertemplate="agent=%{y}<br>metric=%{x}<br>delta=%{z:.3f}<extra></extra>",
            )
        )
    _delta_heatmap_fig.update_layout(
        title="Judge metric mean deltas by agent (v2 - v1)",
        template="plotly_white",
        height=420,
        margin={"l": 80, "r": 30, "t": 60, "b": 90},
    )
    _delta_heatmap_fig.update_xaxes(tickangle=-35, automargin=True)

    _save_status = mo.md("")
    if save_contrastive_svgs.value:
        out_dir = Path(__file__).resolve().parents[0] / "exports" / "plots" / "rlvr_plots"
        out_dir.mkdir(parents=True, exist_ok=True)

        _targets = [
            ("rolling_reward_v1_vs_v2.svg", _rolling_reward_fig),
            ("avg_reward_v1_vs_v2.svg", _avg_reward_fig),
            ("win_rate_v1_vs_v2.svg", _win_rate_fig),
            ("judge_metric_deltas_v2_minus_v1.svg", _delta_heatmap_fig),
        ]

        _saved = []
        _failed = []
        _html_fallback_saved = []
        for _name, _fig in _targets:
            try:
                _fig.write_image(str(out_dir / _name), format="svg", engine="kaleido")
                _saved.append(_name)
            except Exception as _e:
                _failed.append(f"{_name}: {_e}")
                try:
                    _html_name = _name.replace(".svg", ".html")
                    _fig.write_html(str(out_dir / _html_name), include_plotlyjs="cdn")
                    _html_fallback_saved.append(_html_name)
                except Exception:
                    pass

        _blocks = []
        if _saved:
            _blocks.append(
                mo.md(
                    "Saved SVG files to "
                    f"`{out_dir}`:\n" + "\n".join(f"- `{_name}`" for _name in _saved)
                )
            )
        if _failed:
            _blocks.append(
                mo.md(
                    "Some SVG exports failed (usually missing `kaleido` for Plotly static export):\n"
                    + "\n".join(f"- `{_msg}`" for _msg in _failed)
                )
            )
        if _html_fallback_saved:
            _blocks.append(
                mo.md(
                    "Saved HTML fallbacks (interactive) to the same folder:\n"
                    + "\n".join(f"- `{_name}`" for _name in _html_fallback_saved)
                )
            )
        if not _blocks:
            _blocks.append(mo.md("No files were written."))
        _save_status = mo.vstack(_blocks)

    mo.vstack(
        [
            _rolling_reward_fig,
            mo.hstack([_avg_reward_fig, _win_rate_fig]),
            _delta_heatmap_fig,
            _save_status,
        ]
    )
    return


@app.cell
def _():
    return


@app.cell(column=5)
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
    import plotly.graph_objects as go

    return (go,)


@app.cell
def _(go, np):
    rng = np.random.default_rng(42)
    n_weight_samples = 2500
    n_payload_samples = 300

    # Sample candidate reward weights on the simplex.
    weight_vectors = rng.dirichlet(alpha=[1.0, 1.0, 1.0], size=n_weight_samples)
    w_judge = weight_vectors[:, 0]
    w_context = weight_vectors[:, 1]
    w_verbosity = weight_vectors[:, 2]

    # Simulate score payload components.
    judge_breakdown = rng.uniform(0.0, 5.0, size=(n_payload_samples, 6))
    judge_component = judge_breakdown.sum(axis=1) / 30.0
    contextual_relevance = rng.beta(4.0, 2.0, size=n_payload_samples)
    render_validity = rng.choice([0.0, 1.0], size=n_payload_samples, p=[0.15, 0.85])
    verbosity = np.clip(rng.normal(3.5, 0.8, size=n_payload_samples), 0.0, 7.0)

    left_width = 0.6
    right_width = 0.4
    widths = np.where(verbosity <= 0.35, left_width, right_width)
    verbosity_component = np.exp(-0.5 * ((verbosity - 3.5) / widths) ** 2)

    base_components = np.column_stack(
        [judge_component, contextual_relevance, verbosity_component]
    )
    weighted_sum = base_components @ weight_vectors.T
    rewards = render_validity[:, None] * weighted_sum
    mean_reward = rewards.mean(axis=0)
    std_reward = rewards.std(axis=0)

    production_weights = np.array([0.65, 0.10, 0.25], dtype=float)
    production_mean_reward = float(
        (
            render_validity
            * (
                production_weights[0] * judge_component
                + production_weights[1] * contextual_relevance
                + production_weights[2] * verbosity_component
            )
        ).mean()
    )

    _fig = go.Figure()
    _fig.add_trace(
        go.Scatterternary(
            a=w_judge,
            b=w_context,
            c=w_verbosity,
            mode="markers",
            name="Dirichlet samples",
            customdata=np.column_stack([mean_reward, std_reward]),
            marker={
                "size": 5,
                "opacity": 0.8,
                "color": mean_reward,
                "colorscale": "Inferno",
                "showscale": True,
                "colorbar": {"title": "Mean reward"},
            },
            hovertemplate=(
                "judge weight: %{a:.3f}<br>"
                "context weight: %{b:.3f}<br>"
                "verbosity weight: %{c:.3f}<br>"
                "mean reward: %{customdata[0]:.4f}<br>"
                "reward std: %{customdata[1]:.4f}<extra></extra>"
            ),
        )
    )
    _fig.add_trace(
        go.Scatterternary(
            a=[production_weights[0]],
            b=[production_weights[1]],
            c=[production_weights[2]],
            mode="markers+text",
            name="Current production",
            text=[f"current ({production_mean_reward:.4f})"],
            textposition="top center",
            marker={"size": 12, "color": "red", "symbol": "diamond"},
            hovertemplate=(
                "judge weight: %{a:.3f}<br>"
                "context weight: %{b:.3f}<br>"
                "verbosity weight: %{c:.3f}<br>"
                f"mean reward: {production_mean_reward:.4f}<extra></extra>"
            ),
        )
    )
    _fig.update_layout(
        title=(
            "Reward sensitivity to weights — "
            "Dirichlet samples over judge, context and verbosity weights"
        ),
        ternary={
            "sum": 1,
            "aaxis": {"title": "Judge weight"},
            "baxis": {"title": "Context weight"},
            "caxis": {"title": "Verbosity weight"},
        },
        template="plotly_white",
        legend={"orientation": "h", "y": 1.08, "x": 0.0},
    )
    _fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
