"""Compatibility entry point for the persistent dataset reviewer."""

import sys

from apps.review_app import reviewer

if __name__ == "__main__":
    reviewer.main()
else:
    sys.modules[__name__] = reviewer
