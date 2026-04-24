"""
pipeline.py - Project 3
Production RAG pipeline with observability:
  - Latency measurement (per step timing)
  - Cost tracking (tokens and $ per request)
  - Error handling (retries + circuit breaker)
  - Caching (skip LLM for repeated questions)
  - Structured logging (every step logged to terminal)
"""

import os
import time
import uuid
import yaml
import logging
from dotenv import load_dotenv
from groq import Groq

from src.retrieval import Retriever, format_context
from src.metrics import log_request, init_db
from src.cache import get_cached, set_cached, init_cache
from src.error_handler import (
    handle_groq_error,
    validate_llm_response,
    groq_circuit_breaker,
    with_retry,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("rag.pipeline")

LLM_MODEL    = "llama-3.3-70b-versatile"
PROMPTS_FILE = "prompts/rag_prompt.yaml"


def load_prompts(path: str = PROMPTS_FILE) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class RAGPipeline:
    """
    Production RAG pipeline with full observability.

    Every request flows through:
      1. Cache check         → return instantly if seen before
      2. Hybrid retrieval    → BM25 + vector + reranker
      3. LLM generation      → with retry + circuit breaker
      4. Cache storage       → save result for next time
      5. Metrics logging     → always logged even if failed
    """

    def __init__(self):
        self.retriever = Retriever()
        self.client    = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.prompts   = load_prompts()

        # Initialise local databases
        init_db()
        init_cache()

        logger.info(f"RAG Pipeline ready. Model: {LLM_MODEL}")
        print(f"✅ RAG Pipeline ready. Using model: {LLM_MODEL}\n")

    def ask(self, question: str, top_k: int = 5, session_id: str = None) -> dict:
        """
        Ask a question through the full observability pipeline.
        """
        session_id  = session_id or str(uuid.uuid4())
        request_id  = str(uuid.uuid4())[:8]
        total_start = time.perf_counter()

        logger.info(f"[{request_id}] Question: '{question[:60]}'")

        retrieval_ms  = 0
        llm_ms        = 0
        input_tokens  = 0
        output_tokens = 0
        success       = False
        error_message = None

        try:
            # ── Step 1: Check cache ─────────────────────────────────────────
            cached = get_cached(question)

            if cached:
                total_ms = (time.perf_counter() - total_start) * 1000
                success  = True

                logger.info(f"[{request_id}] Cache HIT — skipping LLM ({total_ms:.0f}ms)")

                log_request(
                    question      = question,
                    session_id    = session_id,
                    total_ms      = total_ms,
                    retrieval_ms  = 0,
                    llm_ms        = 0,
                    input_tokens  = 0,
                    output_tokens = 0,
                    success       = True,
                )

                cached["request_id"]  = request_id
                cached["total_ms"]    = total_ms
                cached["tokens_used"] = 0
                return cached

            # ── Step 2: Retrieve relevant chunks ───────────────────────────
            retrieval_start = time.perf_counter()

            logger.info(f"[{request_id}] Retrieving chunks...")
            chunks       = self.retriever.retrieve(question, top_k=top_k)
            retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

            logger.info(
                f"[{request_id}] Retrieved {len(chunks)} chunks "
                f"in {retrieval_ms:.0f}ms"
            )

            if not chunks:
                answer   = "I don't have enough information in the provided documents to answer this question."
                total_ms = (time.perf_counter() - total_start) * 1000
                success  = True
                return {
                    "answer":     answer,
                    "chunks":     [],
                    "total_ms":   total_ms,
                    "from_cache": False,
                    "request_id": request_id,
                }

            # ── Step 3: Build prompt ────────────────────────────────────────
            context       = format_context(chunks)
            prompt_config = self.prompts["rag_prompt"]
            system_msg    = prompt_config["system"]
            user_msg      = prompt_config["user"].format(
                context=context, question=question
            )

            # ── Step 4: Call LLM with error handling ────────────────────────
            llm_start = time.perf_counter()

            logger.info(f"[{request_id}] Calling {LLM_MODEL}...")

            answer, input_tokens, output_tokens = self._call_llm_with_retry(
                system_msg = system_msg,
                user_msg   = user_msg,
                question   = question,
            )

            llm_ms = (time.perf_counter() - llm_start) * 1000
            cost   = (
                input_tokens  * 0.00000059 +
                output_tokens * 0.00000079
            )

            logger.info(
                f"[{request_id}] LLM done in {llm_ms:.0f}ms | "
                f"tokens: {input_tokens + output_tokens} | "
                f"cost: ${cost:.6f}"
            )

            # ── Step 5: Cache the result ────────────────────────────────────
            set_cached(question, answer, chunks)

            success      = True
            total_ms     = (time.perf_counter() - total_start) * 1000
            total_tokens = input_tokens + output_tokens

            logger.info(
                f"[{request_id}] Complete in {total_ms:.0f}ms "
                f"(retrieval: {retrieval_ms:.0f}ms, llm: {llm_ms:.0f}ms)"
            )

            return {
                "answer":       answer,
                "chunks":       chunks,
                "context":      context,
                "tokens_used":  total_tokens,
                "total_ms":     total_ms,
                "retrieval_ms": retrieval_ms,
                "llm_ms":       llm_ms,
                "from_cache":   False,
                "request_id":   request_id,
            }

        except Exception as e:
            error_message = str(e)
            total_ms      = (time.perf_counter() - total_start) * 1000
            logger.error(f"[{request_id}] Failed after {total_ms:.0f}ms: {e}")

            return {
                "answer":     "I encountered an error processing your request. Please try again.",
                "chunks":     [],
                "error":      error_message,
                "total_ms":   total_ms,
                "from_cache": False,
                "request_id": request_id,
            }

        finally:
            # Always log metrics — even if request failed
            log_request(
                question      = question,
                session_id    = session_id,
                total_ms      = (time.perf_counter() - total_start) * 1000,
                retrieval_ms  = retrieval_ms,
                llm_ms        = llm_ms,
                input_tokens  = input_tokens,
                output_tokens = output_tokens,
                success       = success,
                error_message = error_message,
            )

    @with_retry(max_retries=3, delay=2.0)
    def _call_llm_with_retry(
        self,
        system_msg: str,
        user_msg: str,
        question: str,
    ) -> tuple[str, int, int]:
        """
        Call the LLM through the circuit breaker with automatic retry.
        Returns (answer, input_tokens, output_tokens).
        """
        try:
            response = groq_circuit_breaker.call(
                self.client.chat.completions.create,
                model    = LLM_MODEL,
                messages = [
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
                temperature = 0,
                max_tokens  = 500,
            )

            raw_answer    = response.choices[0].message.content
            input_tokens  = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens

            answer = validate_llm_response(raw_answer, question)
            return answer, input_tokens, output_tokens

        except Exception as e:
            raise handle_groq_error(e)