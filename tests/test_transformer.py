import hashlib
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest

from src.ingestion.transformer import MarkdownTransformer
from src.models import Article, Document


FIXTURES = Path(__file__).parent / "fixtures/html"
URL = "https://support.optisigns.com/hc/en-us/articles/42-Screen-setup"
ARTICLE = Article(42, "Screen setup", "<p>Start here.</p>", URL, datetime(2026, 1, 1, tzinfo=UTC))
HEADER = f"# Screen setup\n\nArticle URL: {URL}\n\n"


def convert(tmp_path, html):
    return MarkdownTransformer(tmp_path).transform(replace(ARTICLE, body_html=html)).markdown


def test_document_matches_stored_bytes(tmp_path):
    output = tmp_path / "nested/articles"
    article = replace(ARTICLE, body_html=(FIXTURES / "article.html").read_text(encoding="utf8"))
    original = replace(article)
    doc = MarkdownTransformer(output).transform(article)
    assert article == original
    assert isinstance(doc, Document)
    assert doc.article_id == 42 and doc.source_url == URL
    assert doc.path == output / "42.md"
    assert list(output.iterdir()) == [doc.path]
    payload = doc.path.read_bytes()
    assert payload == doc.markdown.encode("utf-8")
    assert payload.startswith(HEADER.encode()) and b"\r" not in payload
    assert payload.endswith(b"\n") and not payload.endswith(b"\n\n")
    assert doc.content_hash == hashlib.sha256(payload).hexdigest()

    md = doc.markdown
    assert md.count("Screen setup") == 1
    assert "unwanted" not in md and "<iframe" not in md
    assert "**Warning:** Save your changes." in md
    assert "> *Note* — Tiếng Việt & 日本語  \n> Press `Ctrl+S`." in md
    assert "\n---\n" in md
    assert [line for line in md.splitlines() if line.startswith("#")] == [
        "# Screen setup", "## Install", "### Steps", "#### Settings", "##### Options", "###### More",
    ]
    assert (
        "2. Open [Setup](../setup)  \n   Choose a screen.\n"
        "   - Choose **Apps**\n   - Pick a video\n3. Press Save"
    ) in md
    assert "`config.json` and `npm install`" in md
    assert "| Name | Preview |\n| --- | --- |\n| A \\| B | ![Setup screen](/images/setup.png) |" in md
    assert "[Demo](//www.youtube-nocookie.com/embed/abc)" in md


def test_only_equivalent_leading_h1_removed(tmp_path):
    md = convert(tmp_path, "<h1>Screen setup guide</h1><p>Read</p><h1>Screen setup</h1>")
    assert md == HEADER + "# Screen setup guide\n\nRead\n\n# Screen setup\n"
    assert "\n# Screen setup\n" in convert(tmp_path, '<img src="/intro"><h1>Screen setup</h1>')


def test_editor_placeholders_and_split_emphasis(tmp_path):
    html = """<p>Open <strong>me</strong><strong>nu</strong>.</p>
    <h2>&nbsp;</h2><table><tr><td>&nbsp;</td></tr></table>
    <ul><li><ul><li>&nbsp;</li></ul></li></ul><a name="Save"></a>
    <p><strong><strong>Save</strong></strong> <span><strong>Now</strong></span><strong>!</strong></p>"""
    assert convert(tmp_path, html) == HEADER + "Open **menu**.\n\n**Save** **Now!**\n"


def test_removed_inline_noise_does_not_change_spacing(tmp_path):
    html = "<p>Start <script>ignored</script> here.</p>"
    assert convert(tmp_path, html) == convert(tmp_path, ARTICLE.body_html)


def test_code_fences_and_whitespace(tmp_path):
    html = (FIXTURES / "code.html").read_text(encoding="utf8")
    assert convert(tmp_path, html) == (
        HEADER + "Run `` echo `date` ``.\n\n"
        '````python\n  if ready:\n\tprint("<b>")\n\n    print("```")  \n````\n\n'
        "```\n\n  one\n\n\n\ttwo & three\n```\n"
    )


def test_inline_code_does_not_split_table_cells(tmp_path):
    html = """<p>Run <code>cat file | sort</code>.</p>
    <table><tr><th>Command</th><th>Result</th></tr>
    <tr><td><code>cat file | sort</code></td><td>A &amp; B</td></tr></table>"""
    md = convert(tmp_path, html)
    assert "Run `cat file | sort`." in md
    assert r"| `cat file \| sort` | A & B |" in md


def test_unclosed_editor_tags_keep_instructions_and_citation(tmp_path):
    html = '<h2>Install</h2><p>Open <strong>Apps</p><p>See <a href="../help">Help'
    assert convert(tmp_path, html) == HEADER + "## Install\n\nOpen **Apps**\n\nSee [Help](../help)\n"


def test_pre_in_list_and_layout_table(tmp_path):
    html = """<table><tr><td colspan="2"><h3>Check</h3></td></tr>
    <tr><td><ul><li>Run<pre><code class="language-auto">  test
    next</code></pre></li></ul></td><td>Done</td></tr></table>"""
    md = convert(tmp_path, html)
    assert "### Check" in md and "Done" in md
    assert "- Run\n\n  ```\n    test\n      next\n  ```" in md


@pytest.mark.parametrize(("href", "target"), [
    ("../setup", "../setup"),
    ("/hc/en-us/articles/123", "/hc/en-us/articles/123"),
    ("#playback-options", "#playback-options"),
    ("?lang=en&amp;tab=2", "?lang=en&tab=2"),
    ("https://example.org/a_b", "https://example.org/a_b"),
    ("../a b(c)", "../a%20b%28c%29"),
])
def test_links(tmp_path, href, target):
    assert convert(tmp_path, f'<a href="{href}">Guide</a>') == HEADER + f"[Guide]({target})\n"


@pytest.mark.parametrize("section", [
    '<p><a name="PlayBack"></a></p><h2>Play back</h2>',
    '<a id="PlayBack"></a><h2>Play back</h2>',
    '<h2 id="PlayBack">Play back</h2>',
    '<h2><a name="PlayBack"></a>Play back</h2>',
])
def test_referenced_fragment_before_heading(tmp_path, section):
    html = '<p><a href="#PlayBack">Go</a></p>' + section
    assert convert(tmp_path, html) == (
        HEADER + '[Go](#PlayBack)\n\n<a id="PlayBack"></a>\n\n## Play back\n'
    )


def test_anchors_are_case_sensitive_unique_and_deterministic(tmp_path):
    html = """<a href="#App">One</a> <a href="#app">Two</a> <a href="#App">Again</a>
    <p><a name="App" onclick="bad()"></a></p><h3 id="App">First</h3>
    <p id="app">Second</p><a name="APP"></a><h2 id="other">More</h2>"""
    article = replace(ARTICLE, body_html=html)
    transformer = MarkdownTransformer(tmp_path)
    first = transformer.transform(article)
    assert first.markdown.count('<a id="App"></a>') == 1
    assert first.markdown.count('<a id="app"></a>') == 1
    assert first.markdown.count('<a ') == 2
    assert first.markdown.count('](#App)') == 2
    assert "onclick" not in first.markdown
    assert transformer.transform(article) == first
    assert hashlib.sha256(first.path.read_bytes()).hexdigest() == first.content_hash


@pytest.mark.parametrize(("fragment", "target", "escaped"), [
    ("Section%201", "Section%201", "Section%201"),
    ("Undo/Redo", "Undo/Redo", "Undo/Redo"),
    ("A&amp;B", "A&amp;B", "A&amp;B"),
    ("Caf%C3%A9", "Café", "Café"),
])
def test_special_fragment_ids(tmp_path, fragment, target, escaped):
    html = f'<a href="#{fragment}">Go</a><h2 id="{target}">Options</h2>'
    assert f'<a id="{escaped}"></a>' in convert(tmp_path, html)


def test_unsafe_and_missing_anchor_targets_not_generated(tmp_path):
    html = """<a href="#x&quot;onclick=&quot;bad">Go</a>
    <a name="x&quot;onclick=&quot;bad">Keep</a>
    <a href="#missing">Missing</a><nav><a name="missing"></a></nav>"""
    md = convert(tmp_path, html)
    assert "Keep" in md and "[Missing](#missing)" in md
    assert "<a " not in md


def test_instructional_button_keeps_its_label(tmp_path):
    html = """<p><a href="../setup">Open</a> <button onclick="bad()">Save</button></p>
    <button hidden>Hidden</button><button aria-hidden="true">Hidden</button>
    <div class="share-buttons"><button>Share</button></div>"""
    assert convert(tmp_path, html) == HEADER + "[Open](../setup) Save\n"


def test_images_with_text_are_useful(tmp_path):
    assert "![Setup](/step)" in convert(tmp_path, '<img src="/step" alt="Setup">')
    md = convert(tmp_path, '<figure><img src="/step"><figcaption>Setup</figcaption></figure>')
    assert "![](/step)" in md and "Setup" in md


@pytest.mark.parametrize("url", [
    "javaScript:alert(1)", "java&#x09;script:bad", "data:text/html,bad", "vbscript:bad",
    "javascript&amp;colon;bad",
])
def test_untrusted_markup_keeps_visible_text(tmp_path, url):
    html = f"""<p><a href="{url}">Read</a> <img src="{url}" alt="Settings"></p>
    <iframe src="{url}"></iframe><video src="{url}"></video>
    <p>&lt;script&gt; &amp;lt; [click](javascript:bad)</p>"""
    md = convert(tmp_path, html)
    assert "Read Settings" in md and "&lt;" in md
    assert "<script" not in md and r"\[click\](javascript:bad)" in md
    assert "[Read]" not in md and "![" not in md and "[Video]" not in md


def test_media_and_missing_alt(tmp_path):
    md = convert(tmp_path, '<img src="/step"><video><source src="/demo.mp4"></video>')
    assert "![](/step)" in md and "[Video](/demo.mp4)" in md


def test_identical_content_across_runs_and_paths(tmp_path):
    html = "<p>Intro</p>\n<pre>def run():\n    pass\n</pre>"
    article = replace(ARTICLE, body_html=html)
    transformer = MarkdownTransformer(tmp_path)
    first = transformer.transform(article)
    saved = first.path.read_bytes()
    assert transformer.transform(article) == first
    assert first.path.read_bytes() == saved
    for other in [
        article, replace(article, updated_at=article.updated_at + timedelta(days=1)),
        replace(article, body_html=html.replace("\n", "\r\n")),
        replace(article, body_html=html + '<script>bad</script><img class="tracking-pixel" src="/t">'),
    ]:
        doc = MarkdownTransformer(tmp_path / "other").transform(other)
        assert doc.content_hash == first.content_hash
        assert doc.path.read_bytes() == saved


@pytest.mark.parametrize("change", [
    {"title": "Changed: /?*"}, {"source_url": URL + "-updated"}, {"body_html": "Changed"},
])
def test_content_changes_replace_same_path(tmp_path, change):
    transformer = MarkdownTransformer(tmp_path)
    first = transformer.transform(ARTICLE)
    second = transformer.transform(replace(ARTICLE, **change))
    assert first.content_hash != second.content_hash
    assert first.path == second.path
    assert first.path.read_bytes() == second.markdown.encode()


@pytest.mark.parametrize("html", [
    "", " \n\t", "<p>&nbsp;</p><hr>", "<div><br></div>", "<!-- comment -->",
    "<script>run()</script><style>p{}</style>", "<nav>menu</nav>", '<div class="ad">ad</div>',
    "<h1>Screen setup</h1>", f"<h1>Screen setup</h1><p>Article URL: {URL}</p>",
    '<img src="/step">', '<img src="/step" alt="  ">', '<img src="/step" alt="">',
])
def test_invalid_body_preserves_previous_file(tmp_path, html):
    saved = convert(tmp_path, ARTICLE.body_html)
    with pytest.raises(ValueError, match="content"):
        convert(tmp_path, html)
    assert (tmp_path / "42.md").read_bytes() == saved.encode()


@pytest.mark.parametrize("bad_id", [0, -1, True, 1.5, "../escape", "42", None])
def test_invalid_id_has_no_side_effects(tmp_path, bad_id):
    with pytest.raises(ValueError, match="ID"):
        MarkdownTransformer(tmp_path / "articles").transform(replace(ARTICLE, id=bad_id))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", [False, True])
def test_failed_replace_leaves_directory_intact(tmp_path, monkeypatch, existing):
    (tmp_path / "keep").write_bytes(b"unrelated")
    if existing:
        convert(tmp_path, ARTICLE.body_html)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}

    def fail(source, target):
        assert Path(source).parent == tmp_path
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        convert(tmp_path, "new content")
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_interrupted_write_preserves_previous_file(tmp_path, monkeypatch):
    saved = convert(tmp_path, "previous")

    @contextmanager
    def interrupted_file(**options):
        with NamedTemporaryFile(**options) as temp:
            def partial_write(payload):
                temp.file.write(payload[:3])
                raise OSError("disk full")

            temp.write = partial_write
            yield temp

    monkeypatch.setattr("src.ingestion.transformer.NamedTemporaryFile", interrupted_file)
    with pytest.raises(OSError, match="disk full"):
        convert(tmp_path, "new content")
    assert list(tmp_path.iterdir()) == [tmp_path / "42.md"]
    assert (tmp_path / "42.md").read_bytes() == saved.encode()


def test_no_network_config_or_provider_on_import_or_transform(tmp_path):
    script = """
import sys
from pathlib import Path
from datetime import datetime, UTC
def guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'sqlite3.connect'):
        raise AssertionError(event)
sys.addaudithook(guard)
from src.ingestion.transformer import MarkdownTransformer
from src.models import Article
article = Article(1, 'Test', '<p>Hello</p>', 'https://example.org', datetime.now(UTC))
MarkdownTransformer(Path(sys.argv[1])).transform(article)
assert not {'sqlite3', 'google.genai', 'src.config', 'src.ingestion.loader'} & sys.modules.keys()
"""
    env = os.environ.copy()
    for key in ("API_KEY", "FILE_SEARCH_STORE_NAME", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        env.pop(key, None)
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], env=env, check=True,
    )
