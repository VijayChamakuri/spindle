"""Per-runner Prometheus registry and HTTP delivery timings."""

from time import perf_counter

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

PREFIX = "spindle_runner_"
REQUEST_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
TOKEN_SECONDS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


class RunnerMetrics:
    def __init__(self, num_blocks: int) -> None:
        self.registry = CollectorRegistry()
        self.queue = self._hist("queue_time_seconds", "Submit to scheduler admission")
        self.ttft = self._hist("ttft_seconds", "Runner receipt to first content sent")
        self.itl = self._hist(
            "inter_token_latency_seconds", "Time between streamed token chunks", TOKEN_SECONDS
        )
        self.end_to_end = self._hist("request_latency_seconds", "Runner receipt to response end")
        self.requests = Counter(
            PREFIX + "requests_total",
            "Completed chat requests by finish reason and HTTP status",
            ("finish_reason", "status"),
            registry=self.registry,
        )
        self.tokens = Counter(
            PREFIX + "generated_tokens_total",
            "Generated tokens including EOS and any withheld stop tokens",
            registry=self.registry,
        )
        self.kv_in_use = self._gauge("kv_blocks_in_use", "KV blocks allocated to requests")
        self._gauge("kv_blocks_total", "KV pool capacity in blocks").set(num_blocks)
        self.running = self._gauge("running_requests", "Admitted requests")
        self.waiting = self._gauge("waiting_requests", "Requests waiting for admission")
        self.batch_size = self._hist("batch_size", "Admitted batch size per step", BATCH_SIZES)

    def _gauge(self, name: str, description: str) -> Gauge:
        return Gauge(PREFIX + name, description, registry=self.registry)

    def _hist(
        self, name: str, description: str, buckets: tuple[float, ...] = REQUEST_SECONDS
    ) -> Histogram:
        return Histogram(PREFIX + name, description, buckets=buckets, registry=self.registry)


class Delivery:
    """Times the body sent by ASGI and records one outcome per request."""

    def __init__(self, metrics: RunnerMetrics) -> None:
        self.metrics = metrics
        self.started = perf_counter()
        self._first_content = False
        self._last_token: float | None = None
        self._finished = False

    def token_sent(self, content: str) -> None:
        now = perf_counter()
        if content and not self._first_content:
            self.metrics.ttft.observe(now - self.started)
            self._first_content = True
        if self._last_token is not None:
            self.metrics.itl.observe(now - self._last_token)
        self._last_token = now

    def finish(self, status: int, reason: str = "none") -> None:
        if not self._finished:
            self.metrics.requests.labels(finish_reason=reason, status=str(status)).inc()
            self.metrics.end_to_end.observe(perf_counter() - self.started)
            self._finished = True
