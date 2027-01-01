r"""
Deleted elements behind a contact (:mod:`crashproof.explicit.deletion`)
=======================================================================

A contact takes the segments, edges and nodes of deleted elements out. To find them again costs several operations per block of elements,
and in most increments nothing has changed. :class:`DeletionWatch` answers this first: it compares the ``active`` flags of the blocks with those of the last answer.
"""
import torch

__all__ = ['DeletionWatch']


class DeletionWatch:
    r"""Whether an element has been deleted since the last :meth:`take`

    Parameters
    ----------
    blocks : iterable
        Element blocks; those without the attribute ``active`` delete nothing, and a block may occur more than once.
    device : torch.device
        Device of the contact.

    Notes
    -----
    All flags are compared, not their number, so an element that comes back counts too. On a GPU these are three kernel launches, whatever the
    number of blocks. The blocks write their flags in place or replace the tensor: both are seen.
    """

    restart_state = False           # made again after a restart; the first answer is then yes

    def __init__(self, blocks, device):
        self.blocks = list({id(b): b for b in blocks if getattr(b, 'active', None) is not None}.values())
        self.device, self.old = device, None

    def _now(self):
        a = [b.active.reshape(-1).to(self.device) for b in self.blocks]
        return torch.cat(a) if a else torch.zeros(0, dtype=torch.bool, device=self.device)

    def changed_t(self):
        r"""The answer as a bool tensor on the device of the contact, without a synchronisation"""
        now = self._now()
        if self.old is None or len(self.old) != len(now):
            return torch.ones((), dtype=torch.bool, device=self.device)
        return (now != self.old).any()

    def changed(self):
        r"""The answer as a bool; on a GPU one synchronisation"""
        if not self.blocks:
            return self.old is None
        if self.device.type == 'cpu':
            now = self._now()
            return self.old is None or not torch.equal(now, self.old)
        return bool(self.changed_t())

    def take(self):
        r"""Take the present flags as known"""
        now = self._now()
        if self.old is None or len(self.old) != len(now):
            self.old = now.clone()
        else:
            self.old.copy_(now)
