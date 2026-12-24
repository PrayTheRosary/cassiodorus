"""The documentation names only files that exist, so that a renamed module or page is noticed."""

import re
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).parents[1]
CODE_FOLDER = REPOSITORY / "src" / "cassiodorus"
PAGES = [REPOSITORY / "README.md", *sorted((REPOSITORY / "docs").rglob("*.md"))]
LINK = re.compile(r"\]\((?!https?:)([^)#]*)(?:#([^)]*))?\)")
MODULE = re.compile(r"`([a-z_/]+\.py)\b")
DOC_IN_CODE = re.compile(r"docs/[a-z_/-]+\.md")


class DocumentationTest(unittest.TestCase):
    def test_links_lead_to_pages_and_headings(self):
        for page in PAGES:
            for target, heading in LINK.findall(page.read_text()):
                linked_page = (page.parent / target) if target else page
                with self.subTest(page=page.name, link=target, heading=heading):
                    self.assertTrue(linked_page.exists())
                    if heading:
                        self.assertIn(heading, _list_anchors(linked_page))

    def test_named_modules_exist(self):
        modules = [path.relative_to(CODE_FOLDER).as_posix() for path in CODE_FOLDER.rglob("*.py")]
        others = [path.relative_to(REPOSITORY).as_posix() for folder in ("corpus", "tests", "skills")
                  for path in (REPOSITORY / folder).glob("*.py")]
        for page in PAGES:
            for name in MODULE.findall(page.read_text()):
                with self.subTest(page=page.name, module=name):
                    self.assertTrue(any(("/" + path).endswith("/" + name.removeprefix("src/cassiodorus/"))
                                        for path in modules + others))

    def test_pages_named_in_the_code_exist(self):
        for path in CODE_FOLDER.rglob("*.py"):
            for name in DOC_IN_CODE.findall(path.read_text()):
                with self.subTest(module=path.name, page=name):
                    self.assertTrue((REPOSITORY / name).exists())


def _list_anchors(page: Path) -> list[str]:
    """The headings of a page as GitHub names them in links."""
    headings = re.findall(r"^#+ (.*)$", page.read_text(), re.M)
    return [re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings]


if __name__ == "__main__":
    unittest.main()
