"""Evaluation: retrieval metrics, answer and citation judging, report runners."""

from .experiments import add_commands as _add_experiments
from .ranking_experiments import add_commands as _add_ranking
from .runner import add_commands as _add_runner


def add_commands(sub) -> None:
    _add_runner(sub)
    _add_experiments(sub)
    _add_ranking(sub)
