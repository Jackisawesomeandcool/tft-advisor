import pytest

from tft_advisor import model, synthetic
from tft_advisor.advisor import Advisor


@pytest.fixture(scope="session")
def games():
    return synthetic.generate(n_games=3000, seed=42)


@pytest.fixture(scope="session")
def bundle(games):
    return model.train(games, copies=2, seed=0, max_iter=120)


@pytest.fixture(scope="session")
def advisor(bundle):
    return Advisor(bundle)
