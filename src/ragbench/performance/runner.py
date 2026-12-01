"""Time adapter stages and execute reproducible request workloads."""

import os
import platform
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from itertools import islice
from math import isfinite
from time import perf_counter_ns
from typing import TypeVar

from ragbench.core.exceptions import ConfigError
from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import Dataset, QuerySample, RetrievedDocument
from ragbench.evaluation.runner import validate_ranking
from ragbench.generation.interfaces import BaseGenerator
from ragbench.generation.models import (
    GenerationDataset,
    GenerationSample,
    validate_answer,
)
from ragbench.performance.config import PerformanceSettings
from ragbench.performance.measurement import summarize
from ragbench.performance.models import Environment, Observation, PerformanceEvaluation

_Reply = TypeVar("_Reply")
_Request = tuple[int, QuerySample | GenerationSample]
_NS_PER_SECOND = 1_000_000_000
_USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def benchmark(
    dataset: Dataset | GenerationDataset,
    settings: PerformanceSettings,
    *,
    retriever: BaseRetriever | None = None,
    generator: BaseGenerator | None = None,
) -> PerformanceEvaluation:
    """Run a benchmark. Adapters shared by concurrent workers must be thread-safe."""
    _check_adapters(settings, retriever, generator)

    def measure(request: _Request) -> Observation:
        iteration, sample = request
        return _measure_request(iteration, sample, settings, retriever, generator)

    executor = (
        ThreadPoolExecutor(max_workers=settings.concurrency)
        if settings.concurrency > 1
        else nullcontext()
    )
    with executor as pool:
        warmup = _run_phase(
            pool, dataset, settings, settings.warmup_iterations, measure
        )
        started = perf_counter_ns()
        observations = _run_phase(pool, dataset, settings, settings.iterations, measure)
        elapsed = max(perf_counter_ns() - started, 1) / _NS_PER_SECOND

    return PerformanceEvaluation(
        settings=settings,
        environment=Environment(
            python_version=platform.python_version(),
            platform=platform.platform(),
            machine=platform.machine(),
            processor=platform.processor(),
            logical_cpus=os.cpu_count(),
            context=settings.environment,
        ),
        warmup=warmup,
        observations=observations,
        summary=summarize(observations, elapsed, settings.mode),
    )


def _check_adapters(
    settings: PerformanceSettings,
    retriever: BaseRetriever | None,
    generator: BaseGenerator | None,
) -> None:
    if (retriever is not None) != (settings.mode in ("retrieval", "end_to_end")):
        raise ConfigError(f"retriever does not match benchmark mode {settings.mode!r}")
    if (generator is not None) != (settings.mode in ("generation", "end_to_end")):
        raise ConfigError(f"generator does not match benchmark mode {settings.mode!r}")
    if (
        settings.mode == "end_to_end"
        and type(generator).generate_with_context is BaseGenerator.generate_with_context
    ):
        raise ConfigError(
            "end_to_end mode requires a generator implementing generate_with_context"
        )
    if settings.timeout_seconds is None:
        return
    if (
        retriever is not None
        and type(retriever).retrieve_with_timeout is BaseRetriever.retrieve_with_timeout
    ):
        raise ConfigError(
            "timeout_seconds requires a retriever implementing retrieve_with_timeout"
        )
    if (
        settings.mode == "generation"
        and type(generator).generate_with_timeout is BaseGenerator.generate_with_timeout
    ):
        raise ConfigError(
            "timeout_seconds requires a generator implementing generate_with_timeout"
        )


def _run_phase(
    pool: ThreadPoolExecutor | None,
    dataset: Dataset | GenerationDataset,
    settings: PerformanceSettings,
    iterations: int,
    measure: Callable[[_Request], Observation],
) -> list[Observation]:
    requests = (
        (iteration, sample)
        for iteration in range(1, iterations + 1)
        for sample in dataset.queries
    )
    if pool is None:
        return [measure(request) for request in requests]
    if settings.profile == "steady":
        pending_requests = enumerate(requests)
        in_flight = {
            pool.submit(measure, request): index
            for index, request in islice(pending_requests, settings.concurrency)
        }
        completed = {}
        while in_flight:
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for task in finished:
                completed[in_flight.pop(task)] = task.result()
            for index, request in islice(pending_requests, len(finished)):
                in_flight[pool.submit(measure, request)] = index
        return [completed[index] for index in range(len(completed))]
    observations = []
    while burst := list(islice(requests, settings.concurrency)):
        observations.extend(pool.map(measure, burst))
    return observations


def _measure_request(
    iteration: int,
    sample: QuerySample | GenerationSample,
    settings: PerformanceSettings,
    retriever: BaseRetriever | None,
    generator: BaseGenerator | None,
) -> Observation:
    started = perf_counter_ns()
    stage_ms: dict[str, float] = {}
    outcome = "success"
    message = None
    usage: dict[str, int | float] = {}

    def remaining_seconds() -> float | None:
        if settings.timeout_seconds is None:
            return None
        remaining = (
            settings.timeout_seconds - (perf_counter_ns() - started) / _NS_PER_SECOND
        )
        if remaining <= 0:
            raise TimeoutError("request exceeded the configured deadline")
        return remaining

    def timed(stage: str, call: Callable[..., _Reply], *args: object) -> _Reply:
        stage_start = perf_counter_ns()
        try:
            return call(*args)
        finally:
            stage_ms[stage] = (perf_counter_ns() - stage_start) / 1_000_000

    try:
        ranking: list[RetrievedDocument] = []
        if retriever is not None:
            timeout = remaining_seconds()
            if timeout is None:
                results = timed(
                    "retrieval", retriever.retrieve, sample.query, settings.k
                )
            else:
                results = timed(
                    "retrieval",
                    retriever.retrieve_with_timeout,
                    sample.query,
                    settings.k,
                    timeout,
                )
            ranking = validate_ranking(results, settings.k)

        if generator is not None:
            timeout = remaining_seconds()
            if settings.mode == "end_to_end":
                result = timed(
                    "generation",
                    generator.generate_with_context,
                    sample.query,
                    tuple(ranking),
                    timeout,
                )
            elif timeout is None:
                result = timed("generation", generator.generate, sample.query)
            else:
                result = timed(
                    "generation", generator.generate_with_timeout, sample.query, timeout
                )
            usage = _reported_usage(validate_answer(result).usage)

        remaining_seconds()
    except TimeoutError as error:
        outcome = "timeout"
        message = str(error)
    except Exception as error:
        outcome = "error"
        message = f"{type(error).__name__}: {error}"

    elapsed_ms = (perf_counter_ns() - started) / 1_000_000
    if settings.mode == "end_to_end":
        stage_ms["end_to_end"] = elapsed_ms
    return Observation(
        iteration=iteration,
        query_id=sample.query_id,
        outcome=outcome,
        elapsed_ms=elapsed_ms,
        stage_ms=stage_ms,
        message=message,
        usage=usage,
    )


def _reported_usage(raw: dict) -> dict[str, int | float]:
    usage = {}
    for name in _USAGE_FIELDS:
        value = raw.get(name)
        if type(value) is int and value >= 0:
            usage[name] = value
    cost = raw.get("estimated_cost_usd")
    if type(cost) in (float, int) and isfinite(cost) and cost >= 0:
        usage["estimated_cost_usd"] = cost
    return usage
