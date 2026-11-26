* Changed the OVPhysX backend to exchange simulation data with OvPhysX through its ``PhysX.query``,
  ``PhysX.read`` and ``PhysX.write`` API instead of the deprecated tensor and contact bindings.
  :class:`~isaaclab_ov.sim.views.OvPhysxView` keeps one query per object type, maps the engine's rows
  to Isaac Lab's instance order, and converts joint angles between OvPhysX degrees and Isaac Lab
  radians.
* **Breaking:** :class:`~isaaclab_ov.tensor_types.TensorType` is now Isaac Lab's own enum, with the
  names and values of the OvPhysX one. Views accept a member of another enum by its name, so code
  that passes ``ovphysx.types.TensorType`` members keeps working; an ``isinstance`` check against the
  OvPhysX enum does not.
* **Breaking:** :attr:`~isaaclab_ov.sensors.ContactSensor.contact_view` now returns the
  ``CONTACT_SENSOR`` query the sensor keeps, instead of an OvPhysX contact binding. Read it with
  ``PhysX.read``.
