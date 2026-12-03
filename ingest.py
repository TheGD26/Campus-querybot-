"""Build or update the search index from the documents in data/.

Usage:  python3 ingest.py

The app does this automatically on start-up; this script is handy for indexing a
large batch of PDFs up front. Only new or changed files are processed, so running
it again costs nothing unless documents changed.
"""

import os
import sys
from pathlib import Path

from rag import DocumentIndex

BASE_DIR = Path(__file__).resolve().parent


def main():
    client = None
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        try:
            import tomllib

            secrets = BASE_DIR / ".streamlit" / "secrets.toml"
            if secrets.exists():
                key = tomllib.loads(secrets.read_text()).get("OPENAI_API_KEY")
        except Exception:
            pass
    if key:
        from openai import OpenAI

        client = OpenAI(api_key=key, timeout=60)
    else:
        print("No OPENAI_API_KEY found: building the keyword index only (no embeddings).")

    index = DocumentIndex(BASE_DIR / "data", BASE_DIR / "index")
    report = index.sync(client=client, progress=lambda m: print("  " + m))

    stats = index.stats()
    print(f"\nAdded:   {', '.join(report.added) or '-'}")
    print(f"Removed: {', '.join(report.removed) or '-'}")
    if report.embedded_chunks:
        cost = report.embedded_tokens_est / 1_000_000 * 0.02
        print(f"Embedded {report.embedded_chunks} chunks, ~{report.embedded_tokens_est:,} tokens (≈${cost:.4f})")
    print(f"Index:   {stats['documents']} documents, {stats['chunks']} chunks, {stats['embedded']} embedded")
    for err in report.errors:
        print(f"WARNING: {err}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
