"""Python control surface for the dedicated rule-distillation worker."""
from .api import DistillationWorker
from .models import JobHandle

__all__ = ["DistillationWorker", "JobHandle"]
