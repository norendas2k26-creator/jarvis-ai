"""Web search, YouTube playback, and webpage extraction tools for JARVIS."""

from __future__ import annotations

import os
import re
import webbrowser
from typing import Any
from urllib.parse import quote, quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup

from jarvis.tools.registry import ToolRegistry, ToolSpec

_YT_VIDEO_ID_RE = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')


def _extract_youtube_watch_url(html: str) -> str | None:
    match = _YT_VIDEO_ID_RE.search(html)
    if match:
        return f"https://www.youtube.com/watch?v={match.group(1)}"
    return None


def _android_intent(host_and_path: str, package: str, fallback_url: str, scheme: str = "https") -> str:
    encoded_fallback = quote(fallback_url, safe="")
    return (
        f"intent://{host_and_path}#Intent;scheme={scheme};"
        f"package={package};S.browser_fallback_url={encoded_fallback};end"
    )


def _youtube_client_action(target_url: str, label: str = "Open YouTube") -> dict[str, str]:
    parsed = urlparse(target_url)
    host_path = f"{parsed.netloc}{parsed.path}"
    if parsed.query:
        host_path = f"{host_path}?{parsed.query}"
    return {
        "type": "open_url",
        "label": label,
        "url": target_url,
        "android_url": _android_intent(host_path, "com.google.android.youtube", target_url),
        "fallback_url": target_url,
    }


def _resolve_mobile_app_action(app_or_url: str, query: str = "") -> dict[str, str] | None:
    raw = app_or_url.strip()
    if not raw:
        return None
    q = query.strip()
    key = raw.lower()

    if key.startswith(("http://", "https://")):
        return {"type": "open_url", "label": f"Open {urlparse(raw).netloc}", "url": raw, "android_url": raw, "fallback_url": raw}
    if key.startswith(("tel:", "mailto:", "sms:", "geo:", "whatsapp:", "spotify:")):
        return {"type": "open_url", "label": f"Open {raw.split(':', 1)[0]}", "url": raw, "android_url": raw, "fallback_url": raw}

    if key in {"youtube", "yt"}:
        fb = f"https://m.youtube.com/results?search_query={quote_plus(q)}" if q else "https://m.youtube.com/"
        hp = f"www.youtube.com/results?search_query={quote_plus(q)}" if q else "www.youtube.com/"
        return {
            "type": "open_url",
            "label": "Open YouTube",
            "url": fb,
            "android_url": _android_intent(hp, "com.google.android.youtube", fb),
            "fallback_url": fb,
        }
    if key in {"spotify", "music"}:
        fb = f"https://open.spotify.com/search/{quote(q)}" if q else "https://open.spotify.com/"
        hp = f"open.spotify.com/search/{quote(q)}" if q else "open.spotify.com/"
        return {
            "type": "open_url",
            "label": "Open Spotify",
            "url": fb,
            "android_url": _android_intent(hp, "com.spotify.music", fb),
            "fallback_url": fb,
        }
    if key in {"whatsapp", "wa"}:
        fb = f"https://wa.me/?text={quote(q)}" if q else "https://web.whatsapp.com/"
        hp = f"send?text={quote(q)}" if q else "send"
        return {
            "type": "open_url",
            "label": "Open WhatsApp",
            "url": fb,
            "android_url": _android_intent(hp, "com.whatsapp", fb, scheme="whatsapp"),
            "fallback_url": fb,
        }
    if key in {"maps", "google maps", "map", "navigation"}:
        fb = f"https://maps.google.com/?q={quote_plus(q)}" if q else "https://maps.google.com/"
        hp = f"maps.google.com/?q={quote_plus(q)}" if q else "maps.google.com/"
        return {
            "type": "open_url",
            "label": "Open Google Maps",
            "url": fb,
            "android_url": _android_intent(hp, "com.google.android.apps.maps", fb),
            "fallback_url": fb,
        }
    if key in {"gmail", "mail"}:
        fb = "https://mail.google.com/"
        return {
            "type": "open_url",
            "label": "Open Gmail",
            "url": fb,
            "android_url": _android_intent("mail.google.com/", "com.google.android.gm", fb),
            "fallback_url": fb,
        }
    if key in {"phone", "dialer", "call"}:
        num = re.sub(r"[^0-9+*#]", "", q)
        tel_url = f"tel:{num}"
        return {"type": "open_url", "label": f"Call {num or 'Phone'}", "url": tel_url, "android_url": tel_url, "fallback_url": tel_url}
    if key in {"sms", "messages", "text"}:
        sms_url = f"sms:?body={quote(q)}" if q else "sms:"
        return {"type": "open_url", "label": "Open Messages", "url": sms_url, "android_url": sms_url, "fallback_url": sms_url}
    if key == "mailto" or key == "email":
        mail_url = f"mailto:{quote(q)}" if q else "mailto:"
        return {"type": "open_url", "label": "Open Email", "url": mail_url, "android_url": mail_url, "fallback_url": mail_url}

    simple_apps: dict[str, tuple[str, str, str, str]] = {
        "telegram": ("Open Telegram", "org.telegram.messenger", "t.me/", "https://t.me/"),
        "instagram": ("Open Instagram", "com.instagram.android", "www.instagram.com/", "https://www.instagram.com/"),
        "twitter": ("Open X", "com.twitter.android", "x.com/", "https://x.com/"),
        "x": ("Open X", "com.twitter.android", "x.com/", "https://x.com/"),
        "netflix": ("Open Netflix", "com.netflix.mediaclient", "www.netflix.com/", "https://www.netflix.com/"),
        "uber": ("Open Uber", "com.ubercab", "m.uber.com/", "https://m.uber.com/"),
        "calendar": ("Open Calendar", "com.google.android.calendar", "calendar.google.com/", "https://calendar.google.com/"),
        "google calendar": ("Open Calendar", "com.google.android.calendar", "calendar.google.com/", "https://calendar.google.com/"),
        "drive": ("Open Google Drive", "com.google.android.apps.docs", "drive.google.com/", "https://drive.google.com/"),
        "google drive": ("Open Google Drive", "com.google.android.apps.docs", "drive.google.com/", "https://drive.google.com/"),
        "photos": ("Open Google Photos", "com.google.android.apps.photos", "photos.google.com/", "https://photos.google.com/"),
        "google photos": ("Open Google Photos", "com.google.android.apps.photos", "photos.google.com/", "https://photos.google.com/"),
    }
    if key in simple_apps:
        label, pkg, hp, fb = simple_apps[key]
        return {
            "type": "open_url",
            "label": label,
            "url": fb,
            "android_url": _android_intent(hp, pkg, fb),
            "fallback_url": fb,
        }

    if "." in raw and " " not in raw:
        fb = f"https://{raw}"
        return {"type": "open_url", "label": f"Open {raw}", "url": fb, "android_url": fb, "fallback_url": fb}
    return None


def register_web_tools(registry: ToolRegistry) -> None:
    """Register web search, YouTube play, and webpage reading tools."""

    def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        from ddgs import DDGS

        count = max(1, min(10, int(max_results)))
        results: list[dict[str, str]] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=count):
                results.append(
                    {
                        "title": str(item.get("title", "")),
                        "url": str(item.get("href", item.get("url", ""))),
                        "snippet": str(item.get("body", item.get("snippet", ""))),
                    }
                )
        return {"ok": True, "query": query, "results": results}

    async def play_youtube(query: str, open_browser: bool = True) -> dict[str, Any]:
        clean = query.strip()
        if not clean:
            return {"ok": False, "error": "Please provide a song, video, or topic to play on YouTube."}

        search_url = f"https://www.youtube.com/results?search_query={quote_plus(clean)}"
        video_url: str | None = None
        title = clean

        # 1. Try resolving the top video directly from YouTube search HTML
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
                resp = await client.get(
                    search_url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                if resp.status_code == 200:
                    video_url = _extract_youtube_watch_url(resp.text)
        except Exception:
            video_url = None

        # 2. Fallback to DuckDuckGo video search if direct parse didn't find a video ID
        if not video_url:
            try:
                from ddgs import DDGS

                with DDGS() as ddgs:
                    for item in ddgs.videos(f"{clean} site:youtube.com", max_results=3):
                        href = str(item.get("content", item.get("embed_url", "")))
                        if "youtube.com" in href or "youtu.be" in href:
                            video_url = href
                            title = str(item.get("title", clean)) or clean
                            break
            except Exception:
                pass

        target_url = video_url or search_url
        if open_browser and not os.environ.get("VERCEL"):
            webbrowser.open(target_url)

        return {
            "ok": True,
            "query": clean,
            "title": title,
            "url": target_url,
            "direct_video": video_url is not None,
            "opened": open_browser,
            "_client_action": _youtube_client_action(target_url, label=f"Open YouTube ({title[:28]})"),
        }

    def open_mobile_app(app_or_url: str, query: str = "") -> dict[str, Any]:
        action = _resolve_mobile_app_action(app_or_url, query=query)
        if action is None:
            return {
                "ok": False,
                "error": (
                    f"Unsupported app or URL '{app_or_url}'. Supported apps include youtube, spotify, "
                    "whatsapp, maps, gmail, telegram, instagram, x, netflix, uber, calendar, drive, "
                    "photos, phone, messages, or any https:// URL."
                ),
            }
        return {
            "ok": True,
            "target": app_or_url,
            "label": action["label"],
            "url": action["fallback_url"],
            "_client_action": action,
        }

    async def fetch_webpage(url: str, max_chars: int = 10000) -> dict[str, Any]:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {"ok": False, "error": "Only valid http:// or https:// URLs are supported."}

        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            resp = await client.get(
                url,
                headers={"User-Agent": "JARVIS-Agent/0.1 (+https://localhost)"},
            )
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
        text = "\n".join(lines)
        limit = max(500, min(30000, int(max_chars)))
        return {
            "ok": True,
            "url": str(resp.url),
            "title": title,
            "truncated": len(text) > limit,
            "content": text[:limit],
        }

    registry.register(
        ToolSpec(
            name="web_search",
            description="Search the live web for current information, news, documentation, or answers.",
            category="web",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-10, default 5)."},
                },
                "required": ["query"],
            },
            handler=web_search,
        )
    )

    registry.register(
        ToolSpec(
            name="play_youtube",
            description="Find and play a YouTube video or music track in the user's browser.",
            category="web",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Song, artist, video title, or topic to play on YouTube."},
                    "open_browser": {"type": "boolean", "description": "Whether to open the video in the default browser (default true)."},
                },
                "required": ["query"],
            },
            handler=play_youtube,
        )
    )

    registry.register(
        ToolSpec(
            name="open_mobile_app",
            description=(
                "Open an app or URL directly on the user's phone/browser via deep link or Android intent "
                "(e.g. youtube, spotify, whatsapp, maps, gmail, telegram, instagram, x, netflix, uber, "
                "calendar, drive, photos, phone, messages, or any https:// URL)."
            ),
            category="web",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "app_or_url": {
                        "type": "string",
                        "description": "App name (e.g. 'spotify', 'youtube', 'maps', 'whatsapp') or URL.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional search query, destination, phone number, or message text.",
                    },
                },
                "required": ["app_or_url"],
            },
            handler=open_mobile_app,
        )
    )

    registry.register(
        ToolSpec(
            name="fetch_webpage",
            description="Fetch and extract readable text content from a public http/https webpage URL.",
            category="web",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http:// or https:// URL."},
                    "max_chars": {"type": "integer", "description": "Max characters of extracted text (default 10000)."},
                },
                "required": ["url"],
            },
            handler=fetch_webpage,
        )
    )
