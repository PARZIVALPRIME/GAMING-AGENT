# py3.10 shim so the harness (written for 3.11+) behaves: asyncio timeouts are the builtin TimeoutError
import sys
if sys.version_info < (3, 11):
    import asyncio, asyncio.exceptions
    asyncio.exceptions.TimeoutError = TimeoutError
    asyncio.TimeoutError = TimeoutError
