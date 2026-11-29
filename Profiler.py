import os
import time
import threading
import psutil
import torch


class ResourceMeter:

    def __init__(self, interval: float = 0.02):
        self.interval     = interval
        self.process      = psutil.Process(os.getpid())
        self.running      = False
        self.thread       = None
        self.wall_s       = 0.0
        self.cpu_s        = 0.0
        self.start_rss_mb = 0.0
        self.peak_rss_mb  = 0.0
        self.peak_gpu_mb  = 0.0

    def _Rss(self) -> float:
        return self.process.memory_info().rss / 2 ** 20

    def _Sample(self):
        while self.running:
            rss = self._Rss()
            if rss > self.peak_rss_mb:
                self.peak_rss_mb = rss
            time.sleep(self.interval)

    def __enter__(self):
        self.start_rss_mb = self._Rss()
        self.peak_rss_mb  = self.start_rss_mb
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.running = True
        self.thread  = threading.Thread(target=self._Sample, daemon=True)
        self.thread.start()
        self._wall0 = time.perf_counter()
        self._cpu0  = time.process_time()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.wall_s = time.perf_counter() - self._wall0
        self.cpu_s  = time.process_time() - self._cpu0
        self.running = False
        self.thread.join()
        self.peak_rss_mb = max(self.peak_rss_mb, self._Rss())
        if torch.cuda.is_available():
            self.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
        return False

    def Report(self) -> dict:
        return {
            'peak_rss_mb':  self.peak_rss_mb,
            'extra_rss_mb': self.peak_rss_mb - self.start_rss_mb,
            'peak_gpu_mb':  self.peak_gpu_mb,
        }