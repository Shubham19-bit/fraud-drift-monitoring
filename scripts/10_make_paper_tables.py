"""Write the paper's LaTeX tables and number macros: python scripts/10_make_paper_tables.py."""

import sys

from fraudmon.paper_tables import build_all
from fraudmon.runtime import repo_root


def main() -> int:
    for path in build_all(repo_root()):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
