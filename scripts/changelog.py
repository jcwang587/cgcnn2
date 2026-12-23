"""Render GitHub release pages as the flat changelog used by MkDocs.

Preview locally from the repository root with
    gh api 'repos/{owner}/{repo}/releases' --paginate --slurp | python scripts/changelog.py
"""

import json
import re
import sys


def format_notes(body: str) -> str:
    """Keep the changes, contributor credits and comparison in separate blocks."""
    text = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    changes: list[str] = []
    contributors: list[str] = []
    items = changes
    comparison = ""
    continuing = False
    fence = ""

    for line in text.splitlines():
        if fence:
            items[-1] += "\n    " + line
            if line.strip() == fence:
                fence = ""
            continue
        line = line.strip()
        if not line:
            continuing = False
            continue
        if marker := re.match(r"(`{3,}|~{3,})", line):
            # Keep shell comments and flags inside examples out of the changelog.
            fence = marker[1]
            if items:
                items[-1] += "\n\n    " + line
            else:
                items.append(line)
            continuing = False
            continue
        if heading := re.fullmatch(r"#{1,6}\s+(.+)", line):
            # Grouped notes should not add navigation entries under a version.
            name = heading[1].casefold()
            items = contributors if name == "new contributors" else changes
            continuing = False
            continue
        if line.startswith("**Full Changelog**:"):
            comparison = re.sub(
                r":\s*(https://\S+/(?:compare|commits)/(\S+))$",
                r": [\2](\1)",
                line,
            )
            continuing = False
            continue
        if item := re.fullmatch(r"(?:[-*+]|\d+[.)])\s+(.+)", line):
            items.append(item[1])
        elif continuing:
            items[-1] += " " + line
        else:
            # Keep hand-written summaries and releases that predate pull requests.
            items.append(line)
        continuing = True

    blocks = []
    if changes:
        blocks.append("\n".join(f"- {change}" for change in changes))
    if contributors:
        credits = "\n".join(f"- {credit}" for credit in contributors)
        blocks.append(f"### New Contributors\n\n{credits}")
    if comparison:
        blocks.append(comparison)
    return "\n\n".join(blocks)


def render(pages: list[list[dict]]) -> str:
    """Read the nested arrays from gh api --paginate --slurp, newest first."""
    sections = []
    for page in pages:
        for release in page:
            if release["draft"]:
                continue
            title = f"## [{release['tag_name']}]({release['html_url']})"
            date = release["published_at"][:10]
            notes = format_notes(release["body"] or "")
            sections.append(f"{title} - {date}\n\n{notes}".rstrip())
    return "\n\n".join(sections)


if __name__ == "__main__":
    print()
    print(render(json.load(sys.stdin)))
