"""Validate package metadata and, for releases, the selected Git tag."""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

version = re.search(r"project\(\w+\s+VERSION\s+(\d+\.\d+\.\d+)\)", Path("CMakeLists.txt").read_text())[1]
if Path("package.xml").exists() and ET.parse("package.xml").findtext("version") != version:
    sys.exit(f"package.xml must match CMake version {version}")
if len(sys.argv) > 1 and sys.argv[1] != f"v{version}":
    sys.exit(f"Expected tag v{version}")
print(version)
