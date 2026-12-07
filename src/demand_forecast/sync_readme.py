"""Copy the results table from docs/results.md into README.md.

Copies everything between <!-- results:start --> and <!-- results:end -->. The first time,
it replaces the table under '## Results' in the README and adds the same markers there.

Run from the repo root:
    python src/demand_forecast/sync_readme.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "results.md"
README = ROOT / "README.md"
MARKERS = re.compile(r"<!-- results:start -->\n(.*?)<!-- results:end -->", flags=re.DOTALL)


def main():
    m = MARKERS.search(RESULTS.read_text(encoding="utf-8"))
    if not m:
        sys.exit("Results markers not found in docs/results.md")
    block = f"<!-- results:start -->\n{m.group(1)}<!-- results:end -->"

    readme = README.read_text(encoding="utf-8")
    if MARKERS.search(readme):
        readme = MARKERS.sub(lambda _: block, readme, count=1)
    else:
        # First run: swap the first table under '## Results' for the marked block
        table = re.search(r"(## Results\n(?:(?!\n\|).)*\n)((?:\|[^\n]*\n)+)", readme, flags=re.DOTALL)
        if not table:
            sys.exit("No table found under '## Results' in README.md")
        readme = readme[:table.start(2)] + block + "\n" + readme[table.end(2):]

    README.write_text(readme, encoding="utf-8")
    print("README.md results table updated:\n" + m.group(1))


if __name__ == "__main__":
    main()
