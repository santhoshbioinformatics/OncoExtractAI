"""Compatibility entry point for the interactive Streamlit demo."""

import sys

from apps.demo_app import workspace

if __name__ == "__main__":
    workspace.main()
else:
    sys.modules[__name__] = workspace
