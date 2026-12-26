"""pytest runs this file before the tests. The fake key means tests can never use your real one."""

import os

os.environ.pop("GOOGLE_API_KEY", None)
os.environ["GEMINI_API_KEY"] = "fake-key-for-tests"
