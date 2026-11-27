import torch
import torch.nn as nn

class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Multi-label binary cross-entropy loss with support for masked/unknown labels.
    
    Convention:
      - 0: Negative
      - 1: Positive
      - -1 (or any value < 0): Unknown/Unlabeled (masked out from loss calculation)
    """
    def __init__(self, pos_weight=None, reduction="mean"):
        super().__init__()
        self.pos_weight = pos_weight
        self.reduction = reduction
        # reduction='none' allows applying the valid-label mask elementwise
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted raw scores of shape (N, C)
            targets: Target labels of shape (N, C) with values in {0, 1, -1}
        """
        # Create a boolean mask of valid annotations (ignoring unknown/missing labels, e.g., -1)
        valid_mask = (targets >= 0).float()
        
        # Clamp targets to [0, 1] for computing BCE without numerical/value domain issues
        clamped_targets = torch.clamp(targets, min=0.0, max=1.0)
        
        loss = self.bce(logits, clamped_targets)
        loss = loss * valid_mask

        if self.reduction == "mean":
            valid_count = valid_mask.sum()
            return loss.sum() / (valid_count + 1e-8)
        elif self.reduction == "sum":
            return loss.sum()
        return loss
