import importlib.metadata

__version__ = importlib.metadata.version("neworder")

from _neworder_core import (  # ty:ignore[import-not-found]
    Model,
    MonteCarlo,
    SplitMix64,
    checked,
    df,
    freethreaded,
    mpi,
    run,
    thread_id,
    time,
)

from . import logging, timeline
from .domain import Domain, Edge, Space, StateGrid
from .logging import log, verbose
from .mc import as_np
from .timeline import Timestep

__all__: list[str] = [
    "Domain",
    "Edge",
    "Model",
    "MonteCarlo",
    "Space",
    "SplitMix64",
    "StateGrid",
    "Timestep",
    "as_np",
    "checked",
    "df",
    "freethreaded",
    "log",
    "logging",
    "mpi",
    "run",
    "thread_id",
    "time",
    "timeline",
    "verbose",
]
