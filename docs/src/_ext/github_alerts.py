"""Render GitHub alerts (``> [!NOTE]``, ``> [!CAUTION]``, ...) of Markdown sources as Sphinx admonitions.

GitHub shows the blockquote

.. code-block:: markdown

	> [!CAUTION]
	> **Title.** Body.

as a coloured callout; MyST reads it as a plain blockquote. This extension rewrites it, before parsing, into the MyST
admonition (``colon_fence`` extension)

.. code-block:: markdown

	::::{caution}
	**Title.** Body.
	::::

for every text the MyST parser reads (Markdown documents and ``.. include:: :parser: myst_parser.sphinx_``) and every
Markdown file included by the MyST ``{include}`` directive (``include-read`` event), so the READMEs stay GitHub-native
and render the same in both places. Lines inside fenced code blocks are left unchanged.
"""

import re

from myst_parser.parsers.sphinx_ import MystParser
from sphinx.application import Sphinx

#: GitHub alert type -> docutils admonition directive
ALERT_DIRECTIVES = {
	"NOTE": "note",
	"TIP": "tip",
	"IMPORTANT": "important",
	"WARNING": "warning",
	"CAUTION": "caution",
}

_ALERT_START = re.compile(r"^(?P<indent>\s*)>\s*\[!(?P<kind>[A-Z]+)\]\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def _strip_quote(line: str, indent: str) -> str | None:
	"""Return the line without its blockquote marker ``>`` (and one space), None if it is not quoted."""
	body = line[len(indent) :] if line.startswith(indent) else line.lstrip()
	if not body.startswith(">"):
		return None
	body = body[1:]
	return body[1:] if body.startswith(" ") else body


def convert_github_alerts(text: str) -> str:
	"""Rewrite the GitHub alerts of a Markdown text as MyST ``::::{directive}`` admonitions.

	Args:
		text: Markdown source.

	Returns:
		The source with each alert blockquote replaced by an admonition; unknown alert types are left unchanged.
	"""
	lines = text.split("\n")
	out: list[str] = []
	in_fence = False
	i = 0
	while i < len(lines):
		line = lines[i]
		match = None if in_fence else _ALERT_START.match(line)
		if match and match["kind"] in ALERT_DIRECTIVES:
			indent = match["indent"]
			body: list[str] = []
			i += 1
			while i < len(lines):
				stripped = _strip_quote(lines[i], indent)
				if stripped is None:
					break
				body.append(stripped)
				i += 1
			out.append(f"{indent}::::{{{ALERT_DIRECTIVES[match['kind']]}}}")
			out.extend(f"{indent}{b}" if b else "" for b in body)
			out.append(f"{indent}::::")
			continue
		if _FENCE.match(line):
			in_fence = not in_fence
		out.append(line)
		i += 1
	return "\n".join(out)


def _patch_myst_parser() -> None:
	"""Convert the alerts of every text given to :meth:`MystParser.parse` (documents and ``:parser:`` includes)."""
	parse = MystParser.parse
	if getattr(parse, "_github_alerts", False):
		return

	def parse_with_alerts(self, inputstring: str, document) -> None:
		parse(self, convert_github_alerts(inputstring), document)

	parse_with_alerts._github_alerts = True
	MystParser.parse = parse_with_alerts


def _on_include_read(app: Sphinx, relative_path, parent_docname: str, content: list[str]) -> None:
	"""Convert the alerts of an included Markdown file."""
	if str(relative_path).endswith(".md"):
		content[0] = convert_github_alerts(content[0])


def setup(app: Sphinx) -> dict:
	"""Patch the MyST parser and register the ``include-read`` handler."""
	_patch_myst_parser()
	app.connect("include-read", _on_include_read)
	return {"parallel_read_safe": True, "parallel_write_safe": True}
