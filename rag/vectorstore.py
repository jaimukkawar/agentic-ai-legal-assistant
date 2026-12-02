"""
vectorstore.py — Gemini Embeddings and ChromaDB.
"""

import os

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# =========================================================
# GEMINI EMBEDDINGS
# =========================================================

def get_embeddings(api_key: str):

    if not api_key:
        raise ValueError(
            "Google Gemini API key is required for embeddings."
        )

    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key,
    )


# =========================================================
# DOCUMENT CATEGORIZATION
# =========================================================

def categorize_chunks(chunks):

    case_law = []
    contracts = []
    general = []

    for chunk in chunks:

        filename = str(
            chunk.metadata.get("filename", "")
        ).lower()

        source = str(
            chunk.metadata.get("source", "")
        ).lower()

        combined = filename + " " + source

        if (
            "case_law" in combined
            or "case law" in combined
        ):

            case_law.append(chunk)

        elif (
            "contract" in combined
            or "agreement" in combined
        ):

            contracts.append(chunk)

        else:

            general.append(chunk)

    return case_law, contracts, general


# =========================================================
# BUILD CHROMA VECTOR STORES
# =========================================================

def build_vector_stores(
    chunks,
    embeddings,
    persist_dir="./chroma_db_gemini",
):

    os.makedirs(
        persist_dir,
        exist_ok=True,
    )

    case_law, contracts, general = categorize_chunks(
        chunks
    )

    # Ensure every collection has at least one document.
    # This avoids errors when a category has no documents.

    from langchain_core.documents import Document

    if not case_law:

        case_law = [
            Document(
                page_content="No case law documents available.",
                metadata={
                    "filename": "placeholder_case_law",
                    "category": "case_law",
                },
            )
        ]

    if not contracts:

        contracts = [
            Document(
                page_content="No contract documents available.",
                metadata={
                    "filename": "placeholder_contracts",
                    "category": "contracts",
                },
            )
        ]

    if not general:

        general = [
            Document(
                page_content="No general legal documents available.",
                metadata={
                    "filename": "placeholder_general",
                    "category": "general",
                },
            )
        ]

    # Case law collection

    cl_store = Chroma.from_documents(
        documents=case_law,
        embedding=embeddings,
        collection_name="legal_case_law_gemini",
        persist_directory=persist_dir,
    )

    # Contracts collection

    ct_store = Chroma.from_documents(
        documents=contracts,
        embedding=embeddings,
        collection_name="legal_contracts_gemini",
        persist_directory=persist_dir,
    )

    # General collection

    gn_store = Chroma.from_documents(
        documents=general,
        embedding=embeddings,
        collection_name="legal_general_gemini",
        persist_directory=persist_dir,
    )

    return cl_store, ct_store, gn_store


# =========================================================
# LOAD EXISTING VECTOR STORES
# =========================================================

def load_vector_stores(
    embeddings,
    persist_dir="./chroma_db_gemini",
):

    cl_store = Chroma(
        collection_name="legal_case_law_gemini",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    ct_store = Chroma(
        collection_name="legal_contracts_gemini",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    gn_store = Chroma(
        collection_name="legal_general_gemini",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    return cl_store, ct_store, gn_store