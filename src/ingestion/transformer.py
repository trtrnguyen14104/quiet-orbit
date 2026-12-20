import hashlib
import re
from html import escape, unescape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import PreformattedString
from markdownify import ATX, MarkdownConverter

from src.models import Article, Document


_NOISE = """
    script, style, noscript, template, nav, [role="navigation"], .breadcrumbs,
    .ad, .ads, .advertisement, .ad-banner, .adsbygoogle, [data-ad-slot],
    .social-share, .share-buttons, .share-links, .article-votes, .tracking-pixel,
    button[hidden], button[aria-hidden="true"], input, object, embed,
    img[role="presentation"], img[aria-hidden="true"],
    img[width="1"][height="1"], img[width="0"][height="0"]
"""


class _Anchor(PreformattedString):
    pass


def _preserve_anchors(soup: BeautifulSoup) -> None:
    fragments: set[str] = set()
    for link in soup.select("a[href]"):
        url = link["href"].strip()
        if url.startswith("#"):
            fragment = url[1:]
            fragments.update((fragment, unquote(unescape(fragment))))

    for tag in soup.select("[id], a[name]"):
        if not fragments:
            break
        if tag.find_parent(["pre", "code"]):
            continue
        for target in (tag.get("id"), tag.get("name") if tag.name == "a" else None):
            if target in fragments and re.fullmatch(r"[\w.:%&/-]+", target):
                position = tag.find_parent(re.compile(r"^h[1-6]$")) or tag
                position.insert_before(_Anchor(target))
                fragments.remove(target)


def _destination(url: str) -> str:
    """Keep relative references and protect Markdown destination boundaries."""
    url = url.strip()
    scheme = re.match(r"^([^:/?#]+):", unescape(url))
    if scheme and scheme[1].lower() not in {"http", "https", "mailto", "tel"}:
        return ""
    if re.search(r"[\x00-\x1f\x7f]", url):
        return ""
    return re.sub(r'[\s()<>\\|"`]', lambda m: quote(m[0]), url)


def _clean_links(soup: BeautifulSoup) -> None:
    for media in reversed(soup.find_all(["iframe", "video"])):
        source = media.find("source", src=True)
        url = media.get("src") or (source["src"] if source else "")
        if _destination(url):
            link = soup.new_tag("a", href=url)
            link.string = media.get("title") or "Video"
            media.replace_with(link)
        else:
            media.decompose()

    for tag in soup.find_all(["a", "img"]):
        attr = "href" if tag.name == "a" else "src"
        url = _destination(tag.get(attr, ""))
        if url:
            tag[attr] = url
            tag.attrs.pop("title", None)
        elif tag.name == "img":
            tag.replace_with(tag.get("alt", ""))
        else:
            tag.unwrap()


def _clean(soup: BeautifulSoup, title: str) -> None:
    for tag in soup.select(_NOISE):
        tag.decompose()
    _preserve_anchors(soup)
    _clean_links(soup)

    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol"]):
        if tag.parent and not tag.get_text(strip=True) and not tag.img:
            tag.decompose()
    for bold in soup.find_all("strong"):
        if bold.parent.name == "span" and len(bold.parent.contents) == 1:
            bold.parent.unwrap()
        if bold.parent.name == "strong":
            bold.unwrap()
        elif bold.previous_sibling and bold.previous_sibling.name == "strong":
            bold.previous_sibling.extend(list(bold.contents))
            bold.decompose()
    soup.smooth()

    for table in soup.find_all("table"):
        if table.select_one("h1,h2,h3,h4,h5,h6,ul,ol,pre,table,[rowspan],[colspan]"):
            for tag in table.find_all(["tr", "th", "td"]):
                tag.name = "div"
            table.name = "div"

    first = next((s for s in soup.strings if s.strip()), None)
    heading = first.find_parent("h1") if first else None
    if (
        heading and heading.get_text().split() == title.split()
        and not heading.img and not heading.find_previous("img")
    ):
        heading.decompose()


def _literal(text: str) -> str:
    text = re.sub(r"([\\[\]`])", r"\\\1", text)
    return re.sub(r"<(?=[a-zA-Z!/?])", "&lt;", text)


class _ArticleConverter(MarkdownConverter):
    def process_text(self, el: NavigableString, parent_tags: set[str] | None = None) -> str:
        if isinstance(el, _Anchor):
            return f'<a id="{escape(el)}"></a>'
        text = super().process_text(el, parent_tags)
        # Inline code bypasses escape(), but pipes still delimit table cells.
        if parent_tags and "_noformat" in parent_tags and parent_tags & {"th", "td"}:
            return text.replace("|", r"\|")
        return text

    def escape(self, text: str, parent_tags: set[str]) -> str:
        text = _literal(text.replace("\xa0", " "))
        if parent_tags & {"th", "td"}:
            text = text.replace("|", r"\|")
        return super().escape(text, parent_tags)

    def convert_img(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        alt = self.escape(" ".join(el.get("alt", "").split()), parent_tags)
        return f"![{alt}]({el['src']})"

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        for br in el.find_all("br"):
            br.replace_with("\n")
        code = el.get_text()
        if not code or code.isspace():
            return ""
        classes = el.get("class", [])
        if el.code:
            classes = classes + el.code.get("class", [])
        language = ""
        for name in classes:
            match = re.fullmatch(r"language-([\w.+#-]+)", name)
            if match and match[1] != "auto":
                language = match[1]
        longest = max(map(len, re.findall(r"`+", code)), default=0)
        fence = "`" * max(3, longest + 1)
        end = "" if code.endswith("\n") else "\n"
        return f"\n\n{fence}{language}\n{code}{end}{fence}\n\n"


def _markdown(article: Article) -> str:
    html = article.body_html.replace("\r\n", "\n").replace("\r", "\n")
    soup = BeautifulSoup(html, "html.parser")
    _clean(soup, article.title)
    converter = _ArticleConverter(
        heading_style=ATX, bullets="-", autolinks=False, table_infer_header=True,
        wrap=True, wrap_width=None,
    )
    body = converter.convert_soup(soup).strip()
    citation = f"Article URL: {article.source_url}"
    has_alt = any(img.get("alt", "").strip() for img in soup.find_all("img"))
    if not body or body == citation or not (soup.get_text(strip=True) or has_alt):
        raise ValueError(f"Article {article.id} has no meaningful content")
    title = _literal(" ".join(article.title.splitlines()))
    return f"# {title}\n\n{citation}\n\n{body}\n"


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        temp.write(payload)
        temp.close()
        Path(temp.name).replace(path)


class MarkdownTransformer:
    """Convert an article to a stable UTF-8 Markdown file."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    def transform(self, article: Article) -> Document:
        if type(article.id) is not int or article.id <= 0:
            raise ValueError("Expected a positive integer article ID")
        path = self._output_dir / f"{article.id}.md"
        markdown = _markdown(article)
        payload = markdown.encode("utf-8")
        _write_atomic(path, payload)
        return Document(
            article_id=article.id,
            markdown=markdown,
            path=path,
            source_url=article.source_url,
            content_hash=hashlib.sha256(payload).hexdigest(),
        )
