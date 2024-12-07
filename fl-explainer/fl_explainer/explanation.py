from abc import ABC, abstractmethod
from dataclasses import dataclass
from logging import DEBUG
from pathlib import Path

import numpy as np
from flwr.common import log

from fl_explainer.exceptions import DirectoryNotFoundError


class Explanation(ABC):
    @abstractmethod
    def save(self, filepath: Path, compressed: bool):
        pass


@dataclass
class AttributionExplanation(Explanation):
    attribution: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    attribution_predictions: np.ndarray

    def save(self, filepath: Path, compressed: bool = True):
        assert all(
            v is not None
            for v in [
                self.attribution,
                self.test_images,
                self.test_labels,
                self.attribution_predictions,
            ]
        )

        if not filepath.parent.exists():
            raise DirectoryNotFoundError

        store = np.savez
        if compressed:
            store = np.savez_compressed

        store(
            filepath,
            attribution=self.attribution,
            test_images=self.test_images,
            test_labels=self.test_labels,
            attribution_predictions=self.attribution_predictions,
        )
        log(DEBUG, f"[Explanation] Saved explanation to: {filepath}")
