from typing import Generic, Protocol, TypeVar

from .dataset import AbstractDataset
from .supervision import Supervision


class SupervisionSpec(Protocol):
    """Deferred supervision sample. ``load`` returns one :class:`Supervision`."""

    def load(self, device) -> Supervision:
        """Read this sample on ``device`` and return the supervision sample."""
        ...


SupervisionSpecType = TypeVar("SupervisionSpecType", bound=SupervisionSpec)


class AbstractLazyLoadDataset(AbstractDataset, Generic[SupervisionSpecType]):
    """Load each :class:`SupervisionSpec` into one :class:`Supervision`.

    Specs stay unloaded until :meth:`__getitem__`.
    ``device`` stays ``None`` until :meth:`to`. The caller chooses it.
    """

    def __init__(self, *samples: SupervisionSpecType):
        self.samples = samples
        self.device = None

    def __len__(self) -> int:
        return len(self.samples)

    def to(self, device) -> 'AbstractLazyLoadDataset':
        """Move samples this dataset yields onto ``device``."""

        self.device = device
        return self

    def __getitem__(self, index: int) -> Supervision:
        return self.samples[index].load(self.device)
