from abc import ABC, abstractmethod
from functools import partial
import time
from typing import Any, Callable, Optional

import torch

from fl_explainer.common import ExplainerMethods
from fl_explainer.xai.explanation import Explanation


class Explainer(ABC):
    @abstractmethod
    def explain(
        self,
        net,
        loader,
        device: torch.device,
        timeit: bool = False,
        x_batch: Optional[Any] = None,
        y_batch: Optional[Any] = None,
    ) -> Explanation:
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
    def create_explainer(method: ExplainerMethods, method_kwargs: Optional[dict] = None, **kwargs):
        resolved_kwargs = {}
        if method_kwargs:
            resolved_kwargs.update(method_kwargs)
        resolved_kwargs.update(kwargs)

        class ConcreteExplainer(Explainer):
            def __init__(self, method, kwargs):
                self.__dict__.update(kwargs)
                self.method = method
                if self.method == ExplainerMethods.CUSTOM_AGGREGATE:
                    self._explain = method.get_calculate_func(kwargs)
                else:
                    if kwargs.get("return_rgb", False):
                        self._explain = partial(method.get_calculate_func(), return_rgb=True)
                    else:
                        self._explain = method.get_calculate_func()

            def explain(
                self, net, loader, device: torch.device, timeit: bool = False, x_batch=None, y_batch=None
            ) -> Explanation:
                if timeit:
                    start = time.perf_counter()
                    if loader is not None:
                        result = self._explain(net, loader, device)
                    elif x_batch is not None and y_batch is not None:
                        result = self._explain(net, None, device, x_batch, y_batch)
                    else:
                        raise ValueError("Both loader and x_batch, x_batch can not be None!")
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

            def __repr__(self) -> str:
                return f"{self.method}"

        return ConcreteExplainer(method, resolved_kwargs)
