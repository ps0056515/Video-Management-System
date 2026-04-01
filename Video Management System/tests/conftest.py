import pytest

from app.db import init_db


@pytest.fixture(scope="session", autouse=True)
def _init_db():
    init_db()
    yield
