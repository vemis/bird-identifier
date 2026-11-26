def test_package_imports():
    import birdid
    import birdid.embedding

    assert birdid.__doc__
    assert birdid.embedding.__doc__
