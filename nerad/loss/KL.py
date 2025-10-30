import drjit as dr

from nerad.loss import LossFucntion, loss_registry

@loss_registry.register("KL")
class KLLoss(LossFucntion):
    def compute_loss(self, img, gt):
        return img
