"""
Criteria Builder

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

from pointcept.utils.registry import Registry

LOSSES = Registry("losses")


class Criteria(object):
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else []
        self.criteria = []
        self.criteria_names = []
        for loss_cfg in self.cfg:
            self.criteria.append(LOSSES.build(cfg=loss_cfg))
            # Extract name from type for logging
            self.criteria_names.append(loss_cfg.get("type", f"loss_{len(self.criteria)}"))

    def __call__(self, pred, target, return_dict=False):
        if len(self.criteria) == 0:
            # loss computation occur in model
            return pred
        loss = 0
        loss_dict = {}
        for name, c in zip(self.criteria_names, self.criteria):
            l = c(pred, target)
            loss += l
            loss_dict[name] = l.detach() if hasattr(l, 'detach') else l
        
        if return_dict:
            return loss, loss_dict
        return loss


def build_criteria(cfg):
    return Criteria(cfg)
