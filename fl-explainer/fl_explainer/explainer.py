from abc import ABC, abstractmethod

import torch

from fl_explainer.common import ExplainerMethods
from fl_explainer.explanation import Explanation


class Explainer(ABC):
    @abstractmethod
    def explain(self, net, data, device: torch.device) -> Explanation:
        pass

    @staticmethod
    def create_explainer(method: ExplainerMethods, method_kwargs={}):
        class ConcreteExplainer(Explainer):
            def __init__(self, method, kwargs):
                self.__dict__.update(kwargs)
                self.explain = method.get_calculate_func()

            def explain(self, net, loader, device: torch.device) -> Explanation:
                return self.explain(net, loader, device)

        return ConcreteExplainer(method, method_kwargs)
