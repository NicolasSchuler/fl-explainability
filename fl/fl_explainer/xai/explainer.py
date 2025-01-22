import time
from abc import ABC, abstractmethod
from typing import Callable

import torch

from fl_explainer.common import ExplainerMethods
from fl_explainer.xai.explanation import Explanation


class Explainer(ABC):
    @abstractmethod
    def explain(self, net, loader, device: torch.device) -> Explanation:
        pass

    @abstractmethod
    def explain_with_input(self, net, device, x_batch, y_batch, x_background, y_background) -> Explanation:
        pass

    @abstractmethod
    def _get_explainer_func(self) -> Callable:
        pass

    @abstractmethod
    def _get_explainer_method(self) -> ExplainerMethods:
        pass

    @staticmethod
    def create_explainer(method: ExplainerMethods, method_kwargs={}):
        class ConcreteExplainer(Explainer):
            def __init__(self, method, kwargs):
                self.__dict__.update(kwargs)
                self.method = method
                self._explain = method.get_calculate_func()

            def explain(self, net, loader, device: torch.device, timeit: bool = False) -> Explanation:
                if timeit:
                    start = time.perf_counter()
                    result = self._explain(net, loader, device)
                    end = time.perf_counter()
                    result.start_time = start
                    result.end_time = end
                    return result
                else:
                    return self._explain(net, loader, device)

            def explain_with_input(
                self,
                net: torch.nn.Module,
                device: torch.device,
                x_batch,
                y_batch,
                x_background,
                y_background,
                timeit: bool = False,
            ) -> Explanation:
                if timeit:
                    start = time.perf_counter()
                    result = self._explain(net, None, device, x_batch, y_batch, x_background, y_background)
                    end = time.perf_counter()
                    result.start_time = start
                    result.end_time = end
                    return result
                else:
                    return self._explain(net, None, device, x_batch, y_batch, x_background, y_background)

            def _get_explainer_func(self):
                return self._explain

            def _get_explainer_method(self) -> ExplainerMethods:
                return self.method

        return ConcreteExplainer(method, method_kwargs)
