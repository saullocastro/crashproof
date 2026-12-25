Batching
========

Several coupons can be solved together as one model made of disjoint
meshes, :func:`.concat_models`, which gives the GPU more independent work
per kernel launch. No data structure of the solver knows about
the batch: the elements of different coupons share no node, so their
equations are uncoupled, and the concatenated model advances each coupon
exactly as it would alone, with the increment of the batch.

The concatenation

* appends the nodes and offsets the connectivity of each model by the
  number of nodes before it;
* maps the materials of each model to those of the first one by name, so
  that all coupons share one set of material objects (and one entry per
  material in the constant memory of the fused increment); models with a
  material that the first one lacks cannot be batched;
* keeps the orientations, the prescribed degrees of freedom and their values,
  and the element mass-scaling factors of each model (``ms_factor_override``),
  so that every coupon keeps its own mass;
* renames the node groups ``<k>:<name>``, with the position `k` of the
  model in the batch, so that the history gives the reactions of each
  coupon; ``offsets`` holds the first element of each model;
* requires the same step time and amplitude time for all models, and takes
  the bulk viscosity, the increment factor and the deletion rule of the
  first one.

The increment of the batch is the smallest stable increment over all its
elements, :eq:`ei-dt`, so a coupon with a finer mesh sets the increment of
the others. The energies of :meth:`crashproof.solver.Solver.history` are those
of the whole batch; the reactions and displacements are per coupon.

The gain was measured on the fused CUDA solver with copies of an open-hole
coupon of 45,780 elements, before damage: see :doc:`performance`. With the
eager torch solver batching gave no gain: 141.6 ms per increment for 8
coupons against 17.1 ms for one.
