"""
Step 4: LLM-as-a-judge. Rate one answer on groundedness and relevance.
(The model rates itself, so the scores are indicative only.)
"""
from research_rag import ingest, settings
from research_rag.config import load_credentials
from research_rag.evaluation import GROUNDEDNESS, RELEVANCE, judge
from research_rag.rag import answer_question, build_llm, build_retriever

QUESTION = "What are the key aspects of an Agentic AI systems?"


def main() -> None:
    load_credentials()
    retriever = build_retriever(ingest.load_vectorstore())
    llm = build_llm()

    answer, context = answer_question(QUESTION, retriever, llm)
    grounded = judge(llm, GROUNDEDNESS, QUESTION, context, answer)
    relevant = judge(llm, RELEVANCE, QUESTION, context, answer)

    settings.REPORTS_DIR.mkdir(exist_ok=True)
    out = settings.REPORTS_DIR / "rag_evaluation.md"
    out.write_text(
        f"# Question\n{QUESTION}\n\n# Answer\n{answer}\n\n"
        f"# Groundedness\n{grounded}\n\n# Relevance\n{relevant}\n",
        encoding="utf-8",
    )
    print(f"Evaluation saved: {out}")


if __name__ == "__main__":
    main()