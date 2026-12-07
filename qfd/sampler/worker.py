"""vLLM worker of the paper's runs: value_steer.qfd's worker with the paper's runner (qfd.sampler.runner). Use as
LLM(worker_cls="qfd.sampler.worker.PaperWorker", additional_config={"qfd": {...}})."""
from __future__ import annotations

from value_steer.qfd.worker import QFDWorker


class PaperWorker(QFDWorker):
    def make_runner(self):
        from .runner import PaperRunner
        return PaperRunner(self.vllm_config, self.device)
