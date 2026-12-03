The Smart Campus Query Bot is an AI-powered web application designed to simplify access to essential campus-related information for students and faculty. In many educational institutions, students frequently ask repetitive questions about timetables, faculty contact details, exam schedules, attendance, and academic resources. This project aims to address that inefficiency by providing a centralized, intelligent system that delivers instant and accurate responses.

The system is built using Python and a lightweight web framework such as Streamlit, making it easy to deploy and use. It combines structured datasets (like timetables and faculty information stored in JSON or a database) with natural language processing techniques to understand user queries. The bot can interpret questions in a conversational manner and map them to relevant data, ensuring a smooth user experience.

One of the key features of the project is its ability to handle multiple types of queries. For example, users can request a specific class timetable, check a faculty member’s schedule, or retrieve contact information. Additionally, the system can be extended with a resource recommender module that suggests study materials based on subjects or topics.

To enhance intelligence and flexibility, optional integration with advanced AI APIs can be implemented, allowing the bot to handle more complex queries beyond keyword matching. This makes the system scalable and adaptable for future improvements.

Overall, the Smart Campus Query Bot reduces manual effort, saves time, and improves communication within the campus. It serves as a practical solution for modern educational environments by leveraging AI to automate routine information access, thereby enhancing productivity and user satisfaction.

## How it works (RAG)

The bot is a **retrieval-augmented generation (RAG)** system:

1. **Indexing** — every file in `data/` (PDF notes, `.md`, `.txt`) is split into
   ~300-token chunks, tagged with its file name and page number, and embedded with
   OpenAI `text-embedding-3-small`. The index is saved in `index/`. Only new or
   changed files are processed, so you pay for each document once.
2. **Retrieval** — each question is matched against the chunks with hybrid search:
   BM25 keyword search (exact terms like "RAID 5" or "A*") plus embedding similarity
   (meaning). The top 5 passages are kept.
3. **Generation** — `gpt-4o-mini` answers using only those passages and cites them
   like `[1]`. The sources (file + page) are shown under every answer.

Cost: indexing ~300 pages of notes is about 115k tokens (a fraction of a cent);
each question sends only ~3–4k tokens.

Without an API key the app still works: it shows the best-matching passages from
your documents using keyword search.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To enable AI answers, set `OPENAI_API_KEY` as an environment variable or in
`.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "sk-..."
```

## Adding documents

- **In the app:** use *Add documents* in the sidebar, then *Add to knowledge base*.
- **Or** copy files into the `data/` folder and click *Re-scan data folder* (or run
  `python3 ingest.py`).

Supported: text-based PDFs, `.md` and `.txt`. Scanned PDFs (images of pages) need
OCR first. Campus facts live in `data/campus_info.md`; edit it to update them.

Only `data/campus_info.md` is committed to git — other files in `data/` (e.g. course
notes) and the generated `index/` folder stay on your machine.
