"""
nodes.py — Gemini-powered Agentic RAG nodes.
"""

import json
import re

from typing import Any

from langchain_core.documents import Document


# =========================================================
# PROMPTS
# =========================================================

CLASSIFICATION_PROMPT = """
You are a legal query classification assistant.

Classify the user's legal question into one of these categories:

1. case_law
2. contracts
3. both

Return valid JSON only:

{
    "query_type": "case_law or contracts or both",
    "search_queries": ["search query 1", "search query 2"]
}

User question:
{question}
"""


SUFFICIENCY_PROMPT = """
You are evaluating retrieved legal documents.

Determine whether the retrieved documents contain enough
information to answer the user's legal question.

Question:
{question}

Retrieved context:
{context}

Return valid JSON only:

{
    "is_sufficient": true,
    "reason": "Short explanation"
}

If the documents are insufficient, set is_sufficient to false.
"""


REWRITE_PROMPT = """
You are a legal research assistant.

The previous search did not retrieve sufficient information.

Rewrite the search query to improve retrieval.

Original question:
{question}

Previous search queries:
{queries}

Return valid JSON only:

{
    "search_queries": [
        "improved search query 1",
        "improved search query 2"
    ]
}
"""


ANSWER_PROMPT = """
You are SANVIDHAN, an AI-powered legal assistance assistant.

Your task is to answer legal questions using the retrieved
legal documents.

User question:
{question}

Retrieved legal context:
{context}

Instructions:

1. Answer using the provided context.
2. Do not invent laws, sections, cases, or judgments.
3. Explain legal concepts in simple language.
4. Mention relevant legal provisions when available.
5. Mention case names and citations when present in the documents.
6. If the retrieved documents do not contain enough information,
   clearly say so.
7. Do not present yourself as a lawyer.
8. Inform users that your response is informational and not
   a substitute for professional legal advice.

Provide a structured answer with:

- Introduction
- Relevant legal provisions
- Explanation
- Conclusion

Answer:
"""


# =========================================================
# HELPER: EXTRACT MODEL RESPONSE
# =========================================================

def _response_text(response: Any) -> str:

    content = getattr(
        response,
        "content",
        response,
    )

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        output = []

        for item in content:

            if isinstance(item, dict):

                output.append(
                    str(item.get("text", ""))
                )

            else:

                output.append(
                    str(item)
                )

        return "\n".join(output)

    return str(content)


# =========================================================
# HELPER: PARSE JSON
# =========================================================

def _parse_json(text: str) -> dict:

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    start = text.find("{")
    end = text.rfind("}") + 1

    if start == -1 or end == 0:

        raise ValueError(
            "No JSON object found in response."
        )

    return json.loads(
        text[start:end]
    )


# =========================================================
# HELPER: FORMAT DOCUMENTS
# =========================================================

def _format_docs(docs):

    if not docs:
        return "No relevant documents found."

    formatted = []

    for index, doc in enumerate(docs, start=1):

        filename = doc.metadata.get(
            "filename",
            "Unknown document",
        )

        page = doc.metadata.get(
            "page",
            "N/A",
        )

        content = doc.page_content

        formatted.append(
            f"""
Document {index}
Filename: {filename}
Page: {page}

Content:
{content}
"""
        )

    return "\n\n".join(formatted)


# =========================================================
# HELPER: SAFE MODEL INVOCATION
# =========================================================

def _invoke_json(llm, prompt):

    response = llm.invoke(prompt)

    text = _response_text(response)

    return _parse_json(text)


# =========================================================
# CREATE AGENT NODES
# =========================================================

def create_nodes(
    case_law_retriever,
    contracts_retriever,
    general_retriever,
    llm,
):

    # -----------------------------------------------------
    # NODE 1: CLASSIFY
    # -----------------------------------------------------

    def classify_node(state):

        question = state.get(
            "question",
            "",
        )

        steps = list(
            state.get("steps", [])
        )

        try:

            data = _invoke_json(
                llm,
                CLASSIFICATION_PROMPT.format(
                    question=question
                ),
            )

            query_type = data.get(
                "query_type",
                "both",
            )

            search_queries = data.get(
                "search_queries",
                [question],
            )

            if query_type not in [
                "case_law",
                "contracts",
                "both",
            ]:

                query_type = "both"

            if not isinstance(search_queries, list):
                search_queries = [question]

            if not search_queries:
                search_queries = [question]

        except Exception:

            query_type = "both"

            search_queries = [question]

        steps.append(
            f"Classified query as: {query_type}"
        )

        return {
            "query_type": query_type,
            "search_queries": search_queries,
            "steps": steps,
        }


    # -----------------------------------------------------
    # NODE 2: RETRIEVE
    # -----------------------------------------------------

    def retrieve_node(state):

        query_type = state.get(
            "query_type",
            "both",
        )

        search_queries = state.get(
            "search_queries",
            [],
        )

        question = state.get(
            "question",
            "",
        )

        if not search_queries:
            search_queries = [question]

        retrieved_docs = []

        steps = list(
            state.get("steps", [])
        )

        retrievers = []

        if query_type in [
            "case_law",
            "both",
        ]:

            retrievers.append(
                case_law_retriever
            )

        if query_type in [
            "contracts",
            "both",
        ]:

            retrievers.append(
                contracts_retriever
            )

        retrievers.append(
            general_retriever
        )

        for query in search_queries:

            for retriever in retrievers:

                try:

                    docs = retriever.invoke(
                        query
                    )

                    retrieved_docs.extend(
                        docs
                    )

                except Exception as error:

                    steps.append(
                        f"Retrieval warning: {error}"
                    )

        # Remove duplicate documents
        unique_docs = []

        seen = set()

        for doc in retrieved_docs:

            key = (
                doc.page_content,
                doc.metadata.get("filename", ""),
            )

            if key not in seen:

                seen.add(key)

                unique_docs.append(doc)

        steps.append(
            f"Retrieved {len(unique_docs)} documents."
        )

        return {
            "retrieved_docs": unique_docs,
            "steps": steps,
        }


    # -----------------------------------------------------
    # NODE 3: ASSESS SUFFICIENCY
    # -----------------------------------------------------

    def assess_node(state):

        question = state.get(
            "question",
            "",
        )

        docs = state.get(
            "retrieved_docs",
            [],
        )

        context = _format_docs(docs)

        steps = list(
            state.get("steps", [])
        )

        try:

            data = _invoke_json(
                llm,
                SUFFICIENCY_PROMPT.format(
                    question=question,
                    context=context[:12000],
                ),
            )

            is_sufficient = bool(
                data.get(
                    "is_sufficient",
                    False,
                )
            )

            reason = data.get(
                "reason",
                "",
            )

        except Exception:

            is_sufficient = bool(docs)

            reason = "Automatic fallback assessment."

        steps.append(
            f"Document sufficiency: {is_sufficient}. {reason}"
        )

        return {
            "is_sufficient": is_sufficient,
            "steps": steps,
        }


    # -----------------------------------------------------
    # NODE 4: REWRITE QUERY
    # -----------------------------------------------------

    def rewrite_node(state):

        question = state.get(
            "question",
            "",
        )

        queries = state.get(
            "search_queries",
            [],
        )

        steps = list(
            state.get("steps", [])
        )

        try:

            data = _invoke_json(
                llm,
                REWRITE_PROMPT.format(
                    question=question,
                    queries=queries,
                ),
            )

            new_queries = data.get(
                "search_queries",
                [question],
            )

            if not isinstance(new_queries, list):
                new_queries = [question]

            if not new_queries:
                new_queries = [question]

        except Exception:

            new_queries = [question]

        steps.append(
            "Rewritten search queries for improved retrieval."
        )

        return {
            "search_queries": new_queries,
            "loop_count": state.get("loop_count", 0) + 1,
            "steps": steps,
        }


    # -----------------------------------------------------
    # NODE 5: GENERATE ANSWER
    # -----------------------------------------------------

    def generate_node(state):

        question = state.get(
            "question",
            "",
        )

        docs = state.get(
            "retrieved_docs",
            [],
        )

        context = _format_docs(docs)

        prompt = ANSWER_PROMPT.format(
            question=question,
            context=context[:16000],
        )

        steps = list(
            state.get("steps", [])
        )

        try:

            response = llm.invoke(
                prompt
            )

            answer = _response_text(
                response
            )

        except Exception as error:

            answer = (
                "I could not generate an answer because "
                f"an error occurred: {error}"
            )

        steps.append(
            "Generated final legal response using Gemini."
        )

        return {
            "answer": answer,
            "steps": steps,
        }


    # -----------------------------------------------------
    # RETURN ALL NODES
    # -----------------------------------------------------

    return {
        "classify": classify_node,
        "retrieve": retrieve_node,
        "assess": assess_node,
        "rewrite": rewrite_node,
        "generate": generate_node,
    }