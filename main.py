"""
BPSS Screening Agentic RAG System

Analyzes BPSS pre-employment screening data across PDFs, DOCX, CSV, and XLSX files.

Usage:
    python main.py                      # Interactive Q&A bot
    python main.py --query "question"   # Single query mode
    python main.py --rebuild            # Force rebuild index from scratch
"""

import argparse
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYMUPDF_MESSAGE"] = "path:NUL"

logging.disable(logging.CRITICAL)

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config import Config
from src.chunker import DocumentChunker
from src.graph import build_agent
from src.loader import DocumentLoader
from src.retriever import HybridRetriever
from src.structured_query import StructuredQueryEngine

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(description="BPSS Screening Agentic RAG System")
    parser.add_argument("--query", "-q", type=str, help="Single question")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild index")
    parser.add_argument("--no-images", action="store_true", help="Skip image processing")
    parser.add_argument("--verbose", action="store_true", help="Show agent reasoning steps")
    return parser.parse_args()


DF_CACHE = "chroma_db/dataframes.pkl"


def initialize_system(config: Config, rebuild: bool = False):
    import pickle
    api_key = config.openai_api_key
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, api_key=api_key)
    llm_fast = ChatOpenAI(model=config.LLM_MODEL_FAST, temperature=config.LLM_TEMPERATURE, api_key=api_key)
    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=api_key)

    retriever = HybridRetriever(config, embeddings, llm_fast)
    loader = DocumentLoader(config)

    if not rebuild and retriever.has_cached_index():
        retriever.load_cached_index()
        if os.path.exists(DF_CACHE):
            with open(DF_CACHE, "rb") as f:
                dataframes = pickle.load(f)
        else:
            dataframes = loader.load_structured_data()
    else:
        documents = loader.load_all(llm=llm if config.PROCESS_IMAGES else None)
        chunker = DocumentChunker(config)
        parent_store, child_chunks = chunker.create_chunks(documents)
        retriever.build_index(child_chunks, parent_store)
        dataframes = loader.load_structured_data()
        with open(DF_CACHE, "wb") as f:
            pickle.dump(dataframes, f)

    query_engine = StructuredQueryEngine(dataframes, llm) if dataframes else None
    agent = build_agent(config, retriever, query_engine)
    return agent


def run_query(agent, question: str) -> str:
    result = agent.invoke({
        "question": question,
        "original_question": question,
        "documents": [],
        "structured_results": "",
        "generation": "",
        "route": "",
        "retry_count": 0,
    })
    return result.get("generation", "No answer generated.")


def main():
    args = parse_args()
    config = Config()

    if args.no_images:
        config.PROCESS_IMAGES = False
    if not args.verbose:
        config.VERBOSE = False

    try:
        t0 = time.time()
        print("Loading...", end=" ", flush=True)
        agent = initialize_system(config, rebuild=args.rebuild)
        print(f"Ready! ({time.time() - t0:.1f}s)\n")
    except ValueError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nBye!")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)

    if args.query:
        try:
            print(run_query(agent, args.query))
        except KeyboardInterrupt:
            print("\nBye!")
        return

    print("=" * 50)
    print("  BPSS Screening Agent  |  Ctrl+C to exit")
    print("=" * 50)
    print()

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue

        try:
            answer = run_query(agent, question)
            print(f"\nBot: {answer}\n")
        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
