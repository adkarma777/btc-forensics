"""
app: the single BTxC Forensix entry point (`python -m app.main`). It only selects a mode and a
command and dispatches to that mode's existing entry module; it contains no ML or forensic logic
and statically imports neither mode (enforced by tests/test_architecture.py).
"""
