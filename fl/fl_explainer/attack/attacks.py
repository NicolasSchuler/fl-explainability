from abc import ABC, abstractmethod
from dataclasses import dataclass
from logging import DEBUG
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from flwr.common import log

from fl_explainer.exceptions import DirectoryNotFoundError


class Attack(ABC):
    @abstractmethod
    def perturb(self, model: torch.nn.Module, input: torch.Tensor, **kwargs) -> Any:
        pass

    @abstractmethod
    def evaluate(self, model: torch.nn.Module, input: torch.Tensor, target, **kwargs) -> Any:
        pass


@dataclass
class AttackResult:
    attack_input: np.ndarray
    attack_output: np.ndarray
    attack_true_target: np.ndarray
    attack_falsified_target: np.ndarray

    start_time: Optional[float] = None
    end_time: Optional[float] = None

    def save(self, filepath: Path, compressed: bool = True):
        assert all(
            v is not None
            for v in [
                self.attack_input,
                self.attack_output,
                self.attack_true_target,
                self.attack_falsified_target,
            ]
        )

        if not filepath.parent.exists():
            raise DirectoryNotFoundError

        store = np.savez
        if compressed:
            store = np.savez_compressed

        store_kwargs = {
            "file": filepath,
            "attack_input": self.attack_input,
            "attack_output": self.attack_output,
            "attack_true_target": self.attack_true_target,
            "attack_falsified_target": self.attack_falsified_target,
        }
        if self.start_time and self.end_time:
            store_kwargs["start_time"] = self.start_time
            store_kwargs["end_time"] = self.end_time
        store(**store_kwargs)
        log(DEBUG, f"[Attack] Saved attack to: {filepath}")
