from openai import OpenAI
from pydantic import BaseModel, Field
from context_surgeon.schemas import Document


class JudgeVerdict(BaseModel):
    score: int = Field(ge=1, le=5, description="1=wrong/hallucinated, 3=partial, 5=completely accurate and grounded")
    is_correct: bool
    reason: str


class AnswerJudge:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.client = OpenAI()
        self.model = model

    def grade(
        self,
        query: str,
        gold_docs: list[Document],
        candidate_answer: str,
    ) -> JudgeVerdict:
        gold_text = "\n\n".join(f"[{d.title}] {d.text}" for d in gold_docs)
        prompt = (
            "You are grading a RAG system's answer against the true ground-truth Wikipedia passages.\n\n"
            f"Question: {query}\n\n"
            f"Ground-Truth Passages:\n{gold_text}\n\n"
            f"System Answer: {candidate_answer}\n\n"
            "Score from 1 to 5 based strictly on whether the System Answer reaches the right "
            "multi-hop conclusion supported by the Ground-Truth Passages without hallucinating."
        )

        response = self.client.beta.chat.completions.parse(
            model=self.model,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
            response_format=JudgeVerdict,
        )
        return response.choices[0].message.parsed
