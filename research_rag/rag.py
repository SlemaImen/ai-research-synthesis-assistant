from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from . import settings

QNA_SYSTEM = """
You are an assistant whose work is to review the articles and provide the appropriate answers from the context.
User input will have the context required by you to answer user questions.
This context will begin with the token: ###Context.
The context contains references to specific portions of a document relevant to the user query.

User questions will begin with the token: ###Question.

Please answer only using the context provided in the input. Do not mention anything about the context in your final answer.

If the answer is not found in the context, respond "I don't know".
"""

QNA_USER = """
###Context
Here are some documents that are relevant to the question mentioned below.
{context}

###Question
{question}
"""


def build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.CHAT_MODEL,
        temperature=0,
        max_tokens=500,
        top_p=0.95,
        frequency_penalty=1.2,
        timeout=120,
        max_retries=5,
    )


def build_retriever(vectorstore, k: int = settings.TOP_K):
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})


def answer_question(question: str, retriever, llm) -> tuple[str, str]:
    """Return (answer, context). The context is kept for the evaluation step."""
    docs = retriever.invoke(question)
    context = ". ".join(d.page_content for d in docs)
    messages = [
        SystemMessage(content=QNA_SYSTEM),
        HumanMessage(content=QNA_USER.format(context=context, question=question)),
    ]
    try:
        return llm.invoke(messages).content, context
    except Exception as exc:
        return f"Sorry, I encountered the following error:\n{exc}", context