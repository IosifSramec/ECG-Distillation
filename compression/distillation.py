"""
Knowledge distillation: a narrower student ECGEncoder learns from a trained baseline (the teacher).

The student is trained with the baseline protocol; the training objective adds one teacher term:
  none       plain cross-entropy on the train persons (control: same small network, no teacher)
  logits     (1 - w) * CE + w * T^2 * KL(softmax(teacher / T) || softmax(student / T))     (Hinton et al.)
  embedding  CE + w * mean(1 - cos(student embedding, teacher embedding))
The teacher is frozen and used in eval mode (BatchNorm running statistics).
"""
import torch
import torch.nn.functional as F

KD_MODES = ("none", "logits", "embedding")


class DistillationLoss:
    def __init__(self, teacher=None, mode="none", weight=0.5, temperature=4.0):
        assert mode in KD_MODES
        assert mode == "none" or teacher is not None
        self.teacher = teacher.eval() if teacher is not None else None
        if self.teacher is not None:
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.mode, self.weight, self.T = mode, weight, temperature

    def __call__(self, student, xb, yb):
        """Returns (loss, student logits)."""
        emb = student.get_embedding(xb)
        logits = student.classifier(emb)
        ce = F.cross_entropy(logits, yb)
        if self.mode == "none":
            return ce, logits
        with torch.no_grad():
            t_emb = self.teacher.get_embedding(xb)
            t_logits = self.teacher.classifier(t_emb)
        if self.mode == "logits":
            kl = F.kl_div(F.log_softmax(logits / self.T, dim=1), F.softmax(t_logits / self.T, dim=1),
                          reduction="batchmean")
            return (1 - self.weight) * ce + self.weight * self.T ** 2 * kl, logits
        cos = F.cosine_similarity(emb, t_emb, dim=1)
        return ce + self.weight * (1 - cos).mean(), logits
