from __future__ import annotations

import threading


class ApiCacheStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.region_detect_hits = 0
        self.region_detect_misses = 0
        self.ocr_hits = 0
        self.ocr_misses = 0

    def record_region_detect_hit(self) -> None:
        with self._lock:
            self.region_detect_hits += 1

    def record_region_detect_miss(self) -> None:
        with self._lock:
            self.region_detect_misses += 1

    def record_ocr_hit(self) -> None:
        with self._lock:
            self.ocr_hits += 1

    def record_ocr_miss(self) -> None:
        with self._lock:
            self.ocr_misses += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            region_total = self.region_detect_hits + self.region_detect_misses
            ocr_total = self.ocr_hits + self.ocr_misses
            return {
                "regionDetect": {
                    "hits": self.region_detect_hits,
                    "misses": self.region_detect_misses,
                    "hitRate": self.region_detect_hits / region_total if region_total else None,
                },
                "ocr": {
                    "hits": self.ocr_hits,
                    "misses": self.ocr_misses,
                    "hitRate": self.ocr_hits / ocr_total if ocr_total else None,
                },
            }

    def reset(self) -> None:
        with self._lock:
            self.region_detect_hits = 0
            self.region_detect_misses = 0
            self.ocr_hits = 0
            self.ocr_misses = 0


api_cache_stats = ApiCacheStats()
