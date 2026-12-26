from typing import IO, Any

__all__ = ["MOST_WITHOUT_BYTES", "read_exactly", "read_most"]

MOST_WITHOUT_BYTES: int

def read_most(f: IO[Any], n: int) -> bytearray | memoryview: ...
def read_exactly(f: IO[Any], n: int) -> bytearray | memoryview: ...
