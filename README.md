# Quiet Orbit

Each run fetches all public [OptiSigns Help Center](https://support.optisigns.com/hc/en-us) articles for `SOURCE_LOCALE` (default `en-us`). It saves `articles/<id>.md` with headings, relative links, code blocks and an `Article URL:` for citations.

## Run locally

Use a Python 3.12 virtual environment. The dry run saves Markdown without credentials or uploads.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python main.py --dry-run
```

Copy [.env.sample](.env.sample) to `.env`. Set `OPENAI_API_KEY` and `VECTOR_STORE_ID` for an empty store in the same project. Leave `DATABASE_URL` blank for SQLite and reuse the Docker volume across runs.

```sh
docker build -t quiet-orbit .
docker run --rm --env-file .env -e DATA_DIR=/data -v orbit-data:/data quiet-orbit
```

For a native sync, export the variables in your shell and run `python main.py` once.

## Daily sync and logs

[Render](render.yaml) runs daily at **14:15 UTC (21:15 Vietnam)** with the OpenAI secrets and a direct Neon `DATABASE_URL` (`sslmode=require`) for persistent state, locking and reports.

The job skips articles with unchanged Markdown SHA-256 and indexing settings. It uploads changes via the OpenAI API and waits for indexing before replacing old links. An unchanged rerun uploads zero files.

**Chunking.** OpenAI uses 800-token windows with 100 tokens of overlap to preserve context. Logs count uploaded and indexed files and estimate chunks per file with `cl100k_base` (700-token stride). When exact counts are unavailable, `chunks_embedded` is null.

**[Render dry-run log](artifacts/render-dry-run.txt)** · 399 articles, 1,094 estimated chunks, 0 failures. For completed syncs, inspect `DATA_DIR/last-run.json` or run `python -m src.export_report` with the Neon URL and store ID to see added, updated and skipped counts.

## Try OptiBot

In [OpenAI Playground](https://platform.openai.com/playground), paste the [system prompt](prompt.txt), enable File Search and select the same store. Ask **“How do I add a YouTube video?”** The single-article test below cites the [YouTube guide](https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns).

<a href="artifacts/assistant.png"><img src="artifacts/assistant.png" width="420" alt="Playground answer showing how to add a YouTube video, the support URL and the cited Markdown file"></a>
