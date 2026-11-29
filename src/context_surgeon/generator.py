import time
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

INPUT_COST_PER_1M = 0.15   # gpt-4o-mini input pricing
OUTPUT_COST_PER_1M = 0.60  # gpt-4o-mini output pricing


class AnswerPayload(BaseModel):
    answer: str
    cited_titles: list[str]
    sufficient_evidence: bool


class GenerationResult(BaseModel):
    answer: str
    cited_titles: list[str]
    sufficient_evidence: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float


class GroundedGenerator:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.client = OpenAI()
        self.model = model

    def generate(self, query: str, context: str) -> GenerationResult:
        system_prompt = (
            "You are a precise question-answering assistant. Answer the user's question "
            "using ONLY the provided context passages. Combine facts across passages when "
            "needed for multi-hop questions. If the context does not contain enough "
            "information to answer confidently, set sufficient_evidence to false and explain "
            "what is missing."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

        t0 = time.perf_counter()
        response = self.client.beta.chat.completions.parse(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=AnswerPayload,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        parsed = response.choices[0].message.parsed
        usage = response.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        cost = (p_tok * INPUT_COST_PER_1M + c_tok * OUTPUT_COST_PER_1M) / 1_000_000

        return GenerationResult(
            answer=parsed.answer,
            cited_titles=parsed.cited_titles,
            sufficient_evidence=parsed.sufficient_evidence,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=cost,
            latency_ms=latency_ms,
        )
