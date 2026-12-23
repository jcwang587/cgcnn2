"""Exercise the same offline JSON-to-Markdown command used by the docs build."""

import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "changelog.py"
REPO = "https://github.com/jcwang587/cgcnn2"


def render(*pages):
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps(pages),
        encoding="utf-8",
        capture_output=True,
        check=True,
    ).stdout


def release(version, body):
    return {
        "tag_name": version,
        "published_at": "2026-12-23T01:27:00Z",
        "html_url": f"{REPO}/releases/tag/{version}",
        "draft": False,
        "body": body,
    }


def test_generated_notes_preserve_links_and_credits():
    body = (
        "<!-- generated\nrelease notes -->\r\n"
        "## What's Changed\r\n"
        f"* Fix the split by @jcwang587 in {REPO}/pull/185\r\n"
        "## New Contributors\r\n"
        f"* @alice made their first contribution in {REPO}/pull/14\r\n"
        f"**Full Changelog**: {REPO}/compare/v1.0.0...v1.0.1"
    )
    assert render([release("v1.0.1", body)]) == (
        f"\n## [v1.0.1]({REPO}/releases/tag/v1.0.1) - 2026-12-23\n\n"
        f"- Fix the split by @jcwang587 in {REPO}/pull/185\n\n"
        "### New Contributors\n\n"
        f"- @alice made their first contribution in {REPO}/pull/14\n\n"
        f"**Full Changelog**: [v1.0.0...v1.0.1]({REPO}/compare/v1.0.0...v1.0.1)\n"
    )


def test_grouped_notes_share_one_list():
    body = (
        "The bundled weights are unchanged.\n\n"
        "## Data and training\n\n"
        "- Preserve the ID `001`\n  when splitting datasets.\n"
        "## Dependencies and documentation\n\n"
        "* Update the quick start."
    )
    page = render([release("v1.0.1", body)])
    assert page.count("##") == 1
    assert page.endswith(
        "- The bundled weights are unchanged.\n"
        "- Preserve the ID `001` when splitting datasets.\n"
        "- Update the quick start.\n"
    )


def test_pages_skip_drafts_and_support_initial_release():
    first = release("v0.3.2", f"**Full Changelog**: {REPO}/commits/v0.3.2")
    page = render([{"draft": True}, release("v0.3.4", None)], [first])
    assert page.count("## [") == 2
    assert page.index("[v0.3.4]") < page.index("[v0.3.2]")
    assert page.endswith(f"**Full Changelog**: [v0.3.2]({REPO}/commits/v0.3.2)\n")


def test_example_is_not_a_heading_or_a_change():
    comparison = f"**Full Changelog**: [diff]({REPO}/compare/v1.0.0...v1.0.1)"
    body = (
        "1. Run the example.\n\n"
        "```sh\n# example\ncgcnn-pr --help\n```\n\n"
        f"2. Review predictions.\n\n{comparison}"
    )
    page = render([release("v1.0.1", body)])
    assert page.endswith(
        "- Run the example.\n\n"
        "    ```sh\n    # example\n    cgcnn-pr --help\n    ```\n"
        f"- Review predictions.\n\n{comparison}\n"
    )
