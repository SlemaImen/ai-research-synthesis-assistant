from langchain_core.messages import HumanMessage, SystemMessage

RATER_SYSTEM = """
You are tasked with rating AI generated answers to questions posed by users.
You will be presented a question, context used by the AI system to generate the answer and an AI generated answer to the question.
In the input, the question will begin with ###Question, the context will begin with ###Context while the AI generated answer will begin with ###Answer.

Evaluation criteria:
The task is to judge the extent to which the metric is followed by the answer.
1 - The metric is not followed at all
2 - The metric is followed only to a limited extent
3 - The metric is followed to a good extent
4 - The metric is followed mostly
5 - The metric is followed completely

Metric:
{metric}

Instructions:
1. First write down the steps that are needed to evaluate the answer as per the metric.
2. Give a step-by-step explanation if the answer adheres to the metric considering the question and context as the input.
3. Next, evaluate the extent to which the metric is followed.
4. Use the previous information to rate the answer using the evaluation criteria and assign a score.
"""

RATER_USER = """
###Question
{question}

###Context
{context}

###Answer
{answer}
"""

GROUNDEDNESS = "The answer should be derived only from the information presented in the context"
RELEVANCE = (
    "Relevance measures how well the answer addresses the main aspects of the question, based on the context.\n"
    "Consider whether all and only the important aspects are contained in the answer when evaluating relevance."
)


def judge(llm, metric: str, question: str, context: str, answer: str) -> str:
    messages = [
        SystemMessage(content=RATER_SYSTEM.format(metric=metric)),
        HumanMessage(content=RATER_USER.format(question=question, context=context, answer=answer)),
    ]
    return llm.invoke(messages).content