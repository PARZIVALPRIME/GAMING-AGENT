"""Stub: enough for Playwright's ASYNC api (sync api unsupported)."""
class greenlet:
    def __init__(self, run=None, parent=None): self.run = run; self.parent = parent
    def switch(self, *a, **k): raise RuntimeError("greenlet stub: sync API unsupported")
_cur = greenlet()
def getcurrent(): return _cur
def settrace(cb): return None
