"""Whole-trajectory motion retargeting of human motion onto MuJoCo humanoid robots.

Run the Unitree G1 pipeline with ``roto INPUT --dataset lafan --out out/walk`` or ``python -m roto``.
The low-level API below is used by the optimizers. See docs/index.md for the G1 workflow.

``q, info = roto.solve(roto.build_problem(clip, robot))`` runs one low-level solve and returns the (T, nq) joint
trajectory and solver info. The G1 entry point also performs retries and independent checks.
``roto.load_robot`` takes a name of ``roto.ROBOTS`` or an
asset directory. Every reader of ``roto.datasets`` has ``load_clip(input, robot, ...)``.

``__all__`` re-exports ``roto.retarget`` on first use (PEP 562), so ``import roto.kin`` loads the core only.
archive/docs/development.md lists the package layers and their import rules.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .retarget.clip import Clip, build_problem, solve_clip
    from .retarget.config import SqpConfig
    from .retarget.problem import ROBOTS, Problem, Robot, Source, load_robot, problem_from_source
    from .retarget.solver import Solver, solve
del TYPE_CHECKING   # keeps the name out of dir(roto)

__version__ = "0.1.0"

__all__ = ["ROBOTS", "Clip", "Problem", "Robot", "Solver", "Source", "SqpConfig", "build_problem", "load_robot",
           "problem_from_source", "solve", "solve_clip"]


def __getattr__(name: str):
    """``roto.retarget.<name>`` for a name of ``__all__``; AttributeError otherwise."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import retarget
    return getattr(retarget, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
