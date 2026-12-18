"""Hardware markers for opt-in integration tests."""


def pytest_configure(config):
    registered = {entry.partition(":")[0].strip() for entry in config.getini("markers")}
    for marker, description in (
        ("cuda", "requires a CUDA device"),
        ("supa", "requires a SUPA device"),
        ("rdma", "requires an RDMA fabric"),
    ):
        if marker not in registered:
            config.addinivalue_line("markers", f"{marker}: {description}")
