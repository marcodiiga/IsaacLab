* Fixed truncated contact points in the OVPhysX contact sensor: OvPhysX sizes the contact data of
  each read exactly, so the per-prim contact data limit no longer drops points.
* Fixed OVPhysX writes that the engine refuses for single rows, such as a velocity on a kinematic body
  in a CPU scene or a joint limit on an axis authored without one, being silently ignored. They now
  raise one :class:`UserWarning`, and the other rows are written.
