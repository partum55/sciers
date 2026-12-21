import sciers


def test_version() -> None:
    assert isinstance(sciers.__version__, str)
    assert sciers.__version__
