"""Gradio application entry point."""

import os

import gradio as gr
import pandas as pd

from .pipeline import *


# ============================================================
# Example research questions
# ============================================================

example_questions = [
    [
        (
            "What are the three attribution "
            "categories introduced by AttrScore, "
            "and what does each category mean?"
        ),
        4
    ],
    [
        (
            "Compare the original RAG architecture "
            "with MMOA-RAG's multi-agent "
            "optimisation approach."
        ),
        6
    ],
    [
        (
            "How does SelfCheckGPT detect "
            "hallucinations without using an "
            "external database?"
        ),
        4
    ],
    [
        (
            "Compare AttrScore, SelfCheckGPT and "
            "self-contradiction detection as "
            "approaches to evaluating truthfulness."
        ),
        7
    ],
    [
        (
            "Why does including a citation not "
            "automatically guarantee that an "
            "answer is truthful?"
        ),
        4
    ],
    [
        (
            "How could retrieval, attribution "
            "verification and self-consistency "
            "checking be combined into one "
            "truthfulness pipeline?"
        ),
        7
    ]
]


# ============================================================
# Safe dashboard initialisation
# ============================================================

def load_dashboard_values():
    """
    Load dashboard data safely.

    The Gradio application should still launch even if
    dashboard data cannot be generated at startup.
    """

    try:
        return get_dashboard_values()

    except Exception as error:

        print(
            "Dashboard initialisation warning:",
            error
        )

        empty_retrieval = pd.DataFrame(
            columns=[
                "Retriever",
                "Hit@5",
                "Recall@5",
                "All Gold@5",
                "Precision@5",
                "MRR",
                "nDCG@5",
                "Latency Seconds"
            ]
        )

        empty_answer_summary = pd.DataFrame(
            columns=[
                "Metric",
                "Result"
            ]
        )

        empty_history = pd.DataFrame(
            columns=[
                "Timestamp",
                "Question",
                "Collection",
                "Abstained",
                "Support Rate",
                "Confidence",
                "Latency Seconds",
                "Status"
            ]
        )

        status = (
            "## Evaluation and operational dashboard\n\n"
            "Dashboard data is not available yet.\n\n"
            f"Startup notice: `{error}`"
        )

        return (
            status,
            empty_retrieval,
            empty_answer_summary,
            empty_history
        )


(
    dashboard_status_value,
    retrieval_dashboard_value,
    answer_summary_dashboard_value,
    live_history_dashboard_value
) = load_dashboard_values()


# ============================================================
# Gradio interface
# ============================================================

with gr.Blocks(
    title="Evidence-Verified GraphRAG Research Agent"
) as papertrail_app:

    gr.Markdown(
        """
# 📚 Evidence-Verified GraphRAG Research Agent

### Pinecone + BM25 + GraphRAG + LangChain + Evidence Verification

Upload scientific research PDFs, create a collection-specific
knowledge graph, retrieve evidence using hybrid retrieval and
GraphRAG, and generate evidence-verified answers with
claim-level verification and confidence-aware abstention.
"""
    )

    with gr.Tabs():

        # ========================================================
        # TAB 1 — Upload and Index
        # ========================================================

        with gr.Tab("1. Upload and Index"):

            gr.Markdown(
                """
### Build the research collection

Upload one or more text-based scientific PDF documents.

The indexing pipeline performs:

**PDF extraction → page-aware chunking → embeddings →
Pinecone → BM25 → knowledge graph → GraphRAG state**
"""
            )

            pdf_upload = gr.File(
                label="Upload PDF research papers",
                file_count="multiple",
                file_types=[".pdf"],
                type="filepath"
            )

            index_button = gr.Button(
                "Index Documents",
                variant="primary"
            )

            index_status = gr.Markdown(
                (
                    "Upload PDFs and click "
                    "**Index Documents**."
                )
            )

            collection_table = gr.Dataframe(
                headers=[
                    "Paper",
                    "Pages",
                    "Chunks"
                ],
                interactive=False,
                wrap=True
            )

            with gr.Accordion(
                "Current knowledge graph",
                open=False
            ):

                graph_output = gr.Plot()

            index_button.click(
                fn=index_uploaded_pdfs_for_gradio,
                inputs=[
                    pdf_upload
                ],
                outputs=[
                    index_status,
                    collection_table,
                    graph_output
                ]
            )

        # ========================================================
        # TAB 2 — Ask Questions
        # ========================================================

        with gr.Tab("2. Ask Questions"):

            gr.Markdown(
                """
### Verified research question answering

Questions are processed through the LangChain-integrated
GraphRAG pipeline and checked against retrieved evidence
before the final answer is returned.
"""
            )

            question_input = gr.Textbox(
                label="Research question",
                placeholder=(
                    "Ask any question related "
                    "to the indexed PDF collection..."
                ),
                lines=3
            )

            top_k_input = gr.Slider(
                minimum=3,
                maximum=10,
                value=6,
                step=1,
                label="Evidence chunks"
            )

            ask_button = gr.Button(
                "Run Verified GraphRAG",
                variant="primary"
            )

            gr.Examples(
                examples=example_questions,
                inputs=[
                    question_input,
                    top_k_input
                ]
            )

            gr.Markdown(
                "## Final answer"
            )

            answer_output = gr.Markdown()

            gr.Markdown(
                "## Verification summary"
            )

            verification_output = gr.Markdown()

            gr.Markdown(
                "## Claim-level verification"
            )

            claims_output = gr.Dataframe(
                headers=[
                    "Claim",
                    "Statement",
                    "Status",
                    "Citations",
                    "Confidence",
                    "Explanation"
                ],
                interactive=False,
                wrap=True
            )

            with gr.Accordion(
                "Retrieved evidence",
                open=False
            ):

                evidence_output = gr.Markdown()

            with gr.Accordion(
                "System diagnostics",
                open=False
            ):

                diagnostics_output = gr.Code(
                    language="python",
                    interactive=False
                )

            ask_button.click(
                fn=run_papertrail_app,
                inputs=[
                    question_input,
                    top_k_input
                ],
                outputs=[
                    answer_output,
                    verification_output,
                    claims_output,
                    evidence_output,
                    diagnostics_output
                ]
            )

            question_input.submit(
                fn=run_papertrail_app,
                inputs=[
                    question_input,
                    top_k_input
                ],
                outputs=[
                    answer_output,
                    verification_output,
                    claims_output,
                    evidence_output,
                    diagnostics_output
                ]
            )

        # ========================================================
        # TAB 3 — Evaluation Dashboard
        # ========================================================

        with gr.Tab(
            "3. Evaluation Dashboard"
        ):

            gr.Markdown(
                """
### Development benchmark and live operational metrics

Saved development benchmark results are displayed separately
from metrics produced by the currently uploaded collection.
"""
            )

            dashboard_status = gr.Markdown(
                dashboard_status_value
            )

            refresh_dashboard_button = gr.Button(
                "Refresh Dashboard"
            )

            gr.Markdown(
                "### Development retrieval results"
            )

            retrieval_dashboard = gr.Dataframe(
                value=retrieval_dashboard_value,
                interactive=False,
                wrap=True
            )

            gr.Markdown(
                "### Development answer metrics"
            )

            answer_summary_dashboard = gr.Dataframe(
                value=answer_summary_dashboard_value,
                interactive=False,
                wrap=True
            )

            gr.Markdown(
                "### Live query history"
            )

            live_history_dashboard = gr.Dataframe(
                value=live_history_dashboard_value,
                interactive=False,
                wrap=True
            )

            refresh_dashboard_button.click(
                fn=load_dashboard_values,
                inputs=[],
                outputs=[
                    dashboard_status,
                    retrieval_dashboard,
                    answer_summary_dashboard,
                    live_history_dashboard
                ]
            )


# ============================================================
# Application entry point
# ============================================================

def main() -> None:

    server_name = os.getenv(
        "GRADIO_SERVER_NAME",
        "127.0.0.1"
    )

    server_port = int(
        os.getenv(
            "PORT",
            "7860"
        )
    )

    share_enabled = (
        os.getenv(
            "GRADIO_SHARE",
            "false"
        ).lower()
        == "true"
    )

    debug_enabled = (
        os.getenv(
            "GRADIO_DEBUG",
            "false"
        ).lower()
        == "true"
    )

    print()
    print("=" * 70)
    print(
        "Evidence-Verified GraphRAG "
        "Research Agent"
    )
    print("=" * 70)

    print(
        "Gradio server:",
        f"http://{server_name}:{server_port}"
    )

    print(
        "Share enabled:",
        share_enabled
    )

    print(
        "Debug enabled:",
        debug_enabled
    )

    print("=" * 70)
    print()

    papertrail_app.queue().launch(
        share=share_enabled,
        debug=debug_enabled,
        show_error=True,
        server_name=server_name,
        server_port=server_port
    )


if __name__ == "__main__":
    main()