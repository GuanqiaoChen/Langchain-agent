from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import List, Dict, Tuple, Any
import logging

from app.core.memory import RedisMemoryStore
from app.services.serp_service import SerpService
from app.services.qdrant_service import QdrantService
from app.utils.embeddings import get_embedding
from app.utils.ranking import rank_results, filter_results
from app.utils.response import format_response

logger = logging.getLogger(__name__)

class AIAgent:
    """Main AI agent that orchestrates the conversation flow and information retrieval"""

    def __init__(self, llm_service):
        """Initialize the AI agent with necessary services

        Args:
            llm_service: Service providing access to the language model
        """
        self.llm = llm_service.get_llm()
        self.memory_store = RedisMemoryStore()
        self.serp_service = SerpService()
        self.qdrant_service = QdrantService()

        self.chat_prompt = PromptTemplate(
            input_variables=["history", "input"],
            template=(
                "You are a helpful, natural conversational assistant.\n\n"
                "Conversation history:\n{history}\n\n"
                "Human: {input}\n"
                "AI:"
            )
        )

        # Strict RAG mode (use_rag=True, use_web=False)
        self.rag_prompt_strict = PromptTemplate(
            input_variables=["history", "context", "input"],
            template=(
                "You are a helpful assistant.\n\n"
                "Conversation history:\n{history}\n\n"
                "Retrieved context:\n{context}\n\n"
                "Rules:\n"
                "- Answer using retrieved context.\n\n"
                "- If no relevant knowledge retrieved, reply: Not Found.\n\n"
                "Human: {input}\n"
                "AI:"
            )
        )

        # RAG+WEB mode (use_web=True): do NOT force NOT_FOUND
        self.rag_prompt_relaxed = PromptTemplate(
            input_variables=["history", "context", "input"],
            template=(
                "You are a helpful assistant.\n\n"
                "Conversation history:\n{history}\n\n"
                "Helpful context (RAG + web snippets):\n{context}\n\n"
                "Instructions:\n"
                "- Use the context when it is relevant.\n"
                "- If context is insufficient, answer normally using your general knowledge.\n\n"
                "Human: {input}\n"
                "AI:"
            )
        )

    async def process_message(
        self,
        message: str,
        session_id: str,
        use_rag: bool = True,
        use_web: bool = False,
    ) -> Tuple[str, List[Dict[str, str]]]:
        history_mem = self.memory_store.get_history(session_id)
        history_str = history_mem.load_memory_variables({}).get("history", "")

        # ------------- Chat-only -------------
        if not use_rag and not use_web:
            chain = LLMChain(llm=self.llm, prompt=self.chat_prompt, verbose=False)
            out = await chain.ainvoke({"input": message, "history": history_str})
            response = out["text"]
            self.memory_store.add_interaction(session_id, message, response)
            return response, []

        # ------------- Retrieval -------------
        embedding = get_embedding(message)

        # Get raw results
        rag_results = self.qdrant_service.search(embedding) if use_rag else []

        web_results = []
        if use_web:
            logger.info(f"Performing web search for query: {message}")
            web_results = self.serp_service.search(message)

        # Sort RAG by its own score (Qdrant score already meaningful)
        rag_sorted = sorted(rag_results, key=lambda x: x.get("score", 0.0), reverse=True)

        # Rank/filter ONLY web
        if web_results:
            ranked_web = rank_results(web_results, embedding)
            filtered_web = filter_results(ranked_web)
        else:
            filtered_web = []

        # Final results: keep RAG first, then web
        filtered_results = rag_sorted[:5] + filtered_web[:5]

        logger.info(
            f"use_rag={use_rag} use_web={use_web} "
            f"rag_results={len(rag_results)} web_results={len(web_results)} "
            f"final_results={len(filtered_results)}"
        )

        # Build context
        context_parts = []
        for r in filtered_results[:5]:
            title = r.get("title") or r.get("source") or "Unknown"
            content = r.get("content") or r.get("snippet") or ""
            score = r.get("score", None)
            url = r.get("url", None)

            header = f"Title: {title}"
            if score is not None:
                try:
                    header += f" | score={float(score):.4f}"
                except Exception:
                    header += f" | score={score}"
            if url:
                header += f" | url={url}"

            context_parts.append(header + "\n" + content.strip())

        context = "\n\n---\n\n".join(context_parts).strip()

        logger.info(f"context_len={len(context)} preview={context[:200]!r}")

        # Debug logs
        logger.info(
            f"use_rag={use_rag} use_web={use_web} "
            f"rag_results={len(rag_results)} web_results={len(web_results)} "
            f"filtered_results={len(filtered_results)}"
        )
        logger.info(f"context_preview={context[:300]!r}")

        # Strict mode: if RAG-only AND no context => NOT_FOUND immediately
        strict_rag_only = (use_rag is True and use_web is False)
        if strict_rag_only and not context:
            response = "NOT_FOUND"
            self.memory_store.add_interaction(session_id, message, response)
            return response, []

        # Pick prompt based on mode
        prompt = self.rag_prompt_strict if strict_rag_only else self.rag_prompt_relaxed

        chain = LLMChain(llm=self.llm, prompt=prompt, verbose=False)

        out = await chain.ainvoke({"input": message, "context": context, "history": history_str})
        response = out["text"]

        # sources (include both rag and web; url optional)
        sources = [
            {
                "title": r.get("title", "Unknown"),
                "url": (r.get("url") or None),
                "snippet": (r.get("content") or "")[:150]
            }
            for r in filtered_results[:5]
        ]

        self.memory_store.add_interaction(session_id, message, response)
        return response, sources