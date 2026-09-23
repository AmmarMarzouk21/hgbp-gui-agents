from urllib.parse import urlparse


def format_current_url(
    url: str | None,
) -> str:
    if not url:
        return "Unknown"

    parsed = urlparse(url)

    result = parsed.path or "/"

    if parsed.query:
        result += f"?{parsed.query}"

    return result
