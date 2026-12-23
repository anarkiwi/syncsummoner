"""Admission and process dispatch for whole-program archive analysis."""

import multiprocessing
from operator import attrgetter
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import gateburner as gb


class Program(NamedTuple):
    """One program's input and the worker arrays allocated beyond its payload."""

    name: str
    args: tuple
    workspace: int


def programs(fn, inputs, workers, total, executor, initializer, initargs=()):
    """Keep one program per slot and return its name alongside each completion."""
    if executor is None:
        stage = gb.Stage(
            fn, executor="process", shared=True, precision="double", workspace=attrgetter("workspace")
        )
        yield from gb.run(
            inputs,
            stage,
            workers=workers,
            window=workers,
            total=total,
            initializer=initializer,
            initargs=initargs,
            label=lambda item: item.name,
            result_key=lambda item: item.name,
        )
        return
    options = {}
    if executor in (gb.ProcessPoolExecutor, ProcessPoolExecutor):
        options.update(
            initializer=initializer, initargs=initargs, mp_context=multiprocessing.get_context("forkserver")
        )
    with executor(max_workers=workers, **options) as pool:
        for item, result in gb.completed(lambda item: pool.submit(fn, item), inputs, workers):
            yield item.name, result
