"""Contact address and installation source in the public documents."""

import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTACT = "tomas.krajca@cvut.cz"
RESERVED_DOMAIN = re.compile(r"@[\w.-]*(\.example|\.invalid|example\.(com|org|net))$", re.IGNORECASE)
ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def tracked_text_files() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    paths = []
    for name in listed:
        path = ROOT / name
        if not path.is_file():
            continue
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        paths.append(path)
    return paths


class ContactAddressTests(unittest.TestCase):
    def test_citation_and_codemeta_name_the_contact(self):
        for name in ("CITATION.cff", "codemeta.json"):
            with self.subTest(file=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn(CONTACT, text)

    @unittest.skipUnless((ROOT / ".git").exists(), "lists the files that git tracks")
    def test_public_files_name_no_other_contact_address(self):
        for path in tracked_text_files():
            for address in ADDRESS.findall(path.read_text(encoding="utf-8")):
                if address == CONTACT or address.lower().startswith("noreply"):
                    continue
                with self.subTest(file=str(path.relative_to(ROOT)), address=address):
                    self.assertRegex(address, RESERVED_DOMAIN)


class InstallationSourceTests(unittest.TestCase):
    def test_readme_and_installation_say_the_package_comes_from_the_repository(self):
        for name in ("README.md", "docs/installation.md"):
            with self.subTest(file=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertRegex(text, r"NeuroSnake is installed from (this|the) repository")
                self.assertIn("PyPI", text)


if __name__ == "__main__":
    unittest.main()
