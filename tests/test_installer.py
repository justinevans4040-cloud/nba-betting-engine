import unittest
from pathlib import Path

from tools.build_installer import OUTPUT, build


class InstallerTests(unittest.TestCase):
    def test_installer_matches_source(self):
        self.assertTrue(OUTPUT.exists(), "Run: python3 tools/build_installer.py")
        self.assertEqual(OUTPUT.read_text(), build(),
                         "deploy/install_odin_nba.sh is stale. Run: python3 tools/build_installer.py")

    def test_installer_has_no_crlf(self):
        self.assertNotIn(b"\r\n", Path(OUTPUT).read_bytes())


if __name__ == "__main__":
    unittest.main()
