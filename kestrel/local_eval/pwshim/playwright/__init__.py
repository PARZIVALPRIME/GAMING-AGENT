"""Minimal stand-in for the `playwright` Python package (async API only), for local evaluation.

The harness (gga/browser.py, gga/inputs.py) drives Chromium through `playwright.async_api`. Where the
Python package is not installed but a Node `playwright-core` is, this module speaks the Playwright
driver's wire protocol directly (`node cli.js run-driver`: 4-byte little-endian length + JSON) and
implements exactly the calls the harness makes. Evaluation-side only: never part of a submission.

Environment:
  GGA_PW_CLI   path to playwright-core/cli.js (default: the first one found in common places)
  GGA_PW_NODE  node binary (default: node)
"""
