# import collections
#
# import torch
# import torchvision.transforms as transforms
#
# ModelResult = collections.namedtuple("ModelResults", "accuracy logit softmax")
#
#
# def metric(model_out, target):
#     if isinstance(target, int):
#         target = torch.tensor([target])
#     reshaped_target = target.reshape(len(target), 1)
#     logit = torch.gather(model_out, 1, reshaped_target).detach()
#     _, pred = torch.max(model_out, dim=1)
#     acc = (pred == target).float()
#     softmax_score = torch.gather(torch.nn.functional.softmax(model_out), 1, reshaped_target).detach()
#     return ModelResult(accuracy=acc, logit=logit, softmax=softmax_score)
#
#
# from captum.robust import AttackComparator
#
# comparator = AttackComparator(forward_func=self.model, metric=metric)
#
# comparator.add_attack(transforms.RandomRotation(degrees=30), "Random Rotation", num_attempts=100)
# comparator.evaluate(torch.from_numpy(x_batch).to(self.device), target=torch.from_numpy(y_batch).to(self.device))
# log(DEBUG, comparator.summary())
# result = [0]
