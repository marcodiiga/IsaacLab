.. _ovphysx-backend:

OvPhysX
========

.. warning::

    Do not combine OvPhysX with the Kit visualizer. Commands such as
    ``physics=ovphysx --visualizer kit`` are unsupported because ovphysx
    loads USD-dependent PhysX plugins from its own package, while Kit already
    owns a separate USD/plugin stack in the same process. Use
    ``--visualizer newton_gl``, ``--visualizer rerun``, ``--visualizer viser``,
    or omit ``--visualizer`` for headless execution.

OvPhysX runs PhysX without Omniverse Kit. It reads scene-level solver settings
from the USD ``PhysicsScene`` prim. :class:`~isaaclab_ov.physics.OvPhysxCfg` holds
GPU buffer settings that USD does not represent.
It can also author selected contact settings onto that prim:
``bounce_threshold_velocity``, ``friction_correlation_distance`` and
``solve_articulation_contact_last``. Optional ``solver_type`` (0 for PGS, 1 for TGS),
``min_position_iteration_count``, ``max_position_iteration_count``,
``min_velocity_iteration_count``, ``max_velocity_iteration_count``,
``friction_offset_threshold``, and ``gpu_max_num_partitions`` preserve task-specific
solver tuning when migrating from Isaac Sim PhysX. Settings left at ``None`` keep
the stage value. GPU partition settings apply only to GPU scenes.

OvPhysX is selected through :class:`~isaaclab_ov.physics.OvPhysxCfg`:

.. code-block:: python

    from isaaclab.sim import SimulationCfg
    from isaaclab_ov.physics import OvPhysxCfg

    sim_cfg = SimulationCfg(physics=OvPhysxCfg())

Why use OvPhysX?
----------------

* **No Kit runtime.** Run headless simulations without Isaac Sim.
* **USD configuration.** Scene-authoring tools can set solver parameters directly
  on the ``PhysicsScene`` prim.

Migrating existing commands
---------------------------

Supported contributed tasks and examples now default to OvPhysX and OVRTX.
Install the ``ov`` extra for these defaults, and use ``--viz newton_rtx`` for
Newton RTX visualization. Tasks with renderer presets keep an explicit Isaac RTX
alternative for their retained Isaac Sim physics path:

.. code-block:: bash

   uv run python scripts/environments/random_agent.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor \
      physics=ovphysx renderer=ovrtx --viz newton_rtx

   uv run --extra isaacsim python scripts/environments/random_agent.py \
      --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor \
      physics=isaacsim_physx renderer=isaacsim_rtx --viz newton_gl

Use only presets listed by the task's ``--help``. Migrated examples that already
accepted ``--physics isaacsim_physx`` retain that explicit option and choose Newton
OpenGL for its default viewer. The launcher warns when an Isaac Sim backend is
selected: the Kit path is deprecated in 3.1 and scheduled for removal in 3.2.
OVRTX and Newton RTX cannot share a process with Kit.

The deprecated Franka absolute-IK alias follows the migrated OvPhysX default.
Prefer its canonical command, ``--task Isaac-Reach-Franka physics=ovphysx presets=diffik_abs``;
the canonical task also exposes ``physics=isaacsim_physx`` during the transition.

What works today
----------------

OvPhysX supports the following components. The notes describe requirements and
limits to consider when configuring a task.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Coverage and limits
   * - Rigid objects and articulations
     - Rigid objects, rigid-object collections, and articulations.
   * - Contact sensing
     - Aggregate and filtered forces, contact points, and contact timing.
       Pose tracking requires one sensor body per environment.
   * - Motion and frame sensing
     - IMU, PVA, and frame transforms. Joint-wrench readings include the root body
       and use the child-side joint frame.
   * - Ray casting
     - Ray casters and ray-cast cameras using Warp meshes. The standard ray caster
       requires static target meshes.
   * - Rendering and scene data
     - Scene-data and frame-view implementations support kit-less consumers,
       including OVRTX. Isaac Sim / Kit cannot share the process.
   * - Deformables
     - Volume and surface deformables on CUDA. Bodies in one view
       need matching node counts; see `Deformable limitations`_.
   * - Heterogeneous cloning
     - Geometry variants with matching body, joint, and tendon layouts;
       see `Heterogeneous cloning`_.

See :doc:`/source/concepts/sensors/index` for sensor configuration and
:doc:`/source/concepts/renderers` for renderer choices.

..
   Implementation history: rigid objects #5426, articulations #5459,
   rigid-object collections #5570, contacts #5422, scene data #5589,
   and frame views #5678 in https://github.com/isaac-sim/IsaacLab/pulls.
   Broader integration work was tracked in issue #5634.
   Check isaaclab_ov implementations and tests when updating this table.

Installation
------------

.. warning::

    DO NOT MERGE: this forward-integration branch is qualified with matching
    development OVStage and OVPhysX wheels. The frozen dependency set installs
    OvPhysX |ovphysx_version| instead. Prepare the environment first, install the
    matching development wheels, then use ``uv run --no-sync`` to preserve
    them. Drop this integration-only guidance before merging the preceding
    changes.

The ``ovphysx`` extra requires OvPhysX |ovphysx_version|. Install it from the repository root with:

.. code-block:: bash

    uv sync --inexact --extra ovphysx --extra test

The ``--inexact`` flag preserves packages installed through other extras.
Use ``--extra ov`` to install both public OvPhysX and OVRTX runtimes with a compatible
OVStage runtime. Keep the runtime versions resolved by the repository's dependency pins together.

Schema registration
~~~~~~~~~~~~~~~~~~~

The ``ov`` and ``ovphysx`` extras install the external ``physx-usd-schemas`` provider
before startup. The OvPhysX backend locates
both PhysX and deformable schema directories without importing the provider,
then registers them before USD population. The already-installed Newton schemas
are also registered. Do not suppress schema-registration errors: late registration
requires a fresh process and cannot recover settings lost during population.

Legacy joint USD
~~~~~~~~~~~~~~~~

OVPhysX 0.7 no longer consumes ``PhysxJointAPI``. In the temporary physics export,
Isaac Lab translates authored ``physxJoint:maxJointVelocity`` and
``physxJoint:armature`` to ``NewtonJointAPI`` values. Angular velocity stays in
USD degrees per second; linear velocity and armature retain their USD units.
Authored modern values take precedence, and existing per-axis PhysX overrides
remain intact. Source assets and the live stage are not edited, so other physics
backends and older OVPhysX runtimes keep their previous behavior.

Unmigrated nonzero legacy ``physxJoint:jointFriction`` is rejected with the joint path.
The dimensionless coefficient has no exact conversion to the new effort-based
friction model. Remove it and retune ``newton:friction`` / ``newton:damping`` or
``PhysxJointAxisAPI`` friction efforts explicitly. Unsupported joint types and
time-sampled legacy settings that cannot be represented also require migration.
This compatibility layer does not promise identical trajectories across PhysX
engine versions.

For scene-time migration without republishing assets, set
``OvPhysxCfg.legacy_joint_friction_replacements`` to a mapping from joint-name
regular expressions to ``(static effort, dynamic effort, viscous coefficient)``.
The values use SI force/torque and viscous units. Only matching revolute and
prismatic joints with nonzero legacy friction are migrated in the private 0.7
export: the legacy property is removed and modern ``PhysxJointAxisAPI`` values
are authored. Existing modern friction opinions take precedence. Other runtimes,
source USD files, and the live stage remain unchanged.

The Allegro reorientation, Kuka-Allegro lift/reorientation, Shadow reorientation,
and Shadow handover presets supply replacements for their affected hand joints.
The profile is ``(0.01, 0.0, 0.0)``: 0.01 N*m static effort, zero dynamic effort,
and zero viscous coefficient. These values match measured OVPhysX 0.6.4 runtime
actuator settings, including the Shadow tendon joints; they are not a numeric
conversion of the legacy asset coefficients. Actuator initialization and runtime
friction randomization continue using effort-valued tensor properties. Merely
copying a legacy coefficient into a modern effort property is not a valid migration.

Testing the Installation
------------------------

First check that the Python package and runtime wheel import correctly:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --no-sync python -c "import ovphysx.types; from isaaclab_ov.physics import OvPhysxCfg; print('OvPhysX runtime OK')"

Then run a small backend smoke test:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --no-sync python -m pytest source/isaaclab_ov/test/assets/test_rigid_object.py::test_rigid_object_real_ovphysx_seams -k cpu

To try a task that declares an OvPhysX physics preset, use the same preset CLI
syntax as the other backends:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --no-sync isaaclab zero_agent --task Isaac-Cartpole-Direct \
              --num_envs 128 --max_steps 64 physics=ovphysx

This command runs a 64-step headless zero-action rollout and then exits.

Supported locomotion environments
---------------------------------

Use the :doc:`environment browser </source/isaaclab/environments>` or task help
for the available ``physics=`` presets. To list launchable combinations:

.. code-block:: bash

   uv run --no-sync isaaclab list_envs --show_presets --keyword Velocity

Playback uses the same ``physics=ovphysx`` selector as training.

.. dropdown:: Locomotion task examples

   * ``Isaac-Ant-Direct``
   * ``Isaac-Humanoid-Direct``
   * ``IsaacContrib-Velocity-Rough-AnymalB``
   * ``IsaacContrib-Velocity-Rough-AnymalC``
   * ``Isaac-Velocity-Flat-AnymalD``
   * ``Isaac-Velocity-Rough-AnymalD``
   * ``IsaacContrib-Velocity-Rough-UnitreeA1``
   * ``IsaacContrib-Velocity-Rough-UnitreeGo1``
   * ``Isaac-Velocity-Rough-UnitreeGo2``
   * ``Isaac-Velocity-Rough-Cassie``
   * ``Isaac-Velocity-Rough-G1``
   * ``Isaac-Velocity-Rough-H1``

Heterogeneous cloning
---------------------

OvPhysX 0.6.3 is required for heterogeneous runtime cloning. Isaac Lab's OvPhysX views
order instances numerically by environment so indexed resets, actions and observations address
the correct variant. Variants may differ in geometry but must preserve body,
joint and tendon layout. Isaac Lab checks prototype rotation axes and tendon layouts,
and an articulation view checks the link count, degree-of-freedom count, base type and
joint types that OVPhysX reports for the articulations it matches.

The clone context compiles the plan's prototypes and world assignments once.
The physics manager attaches one exported stage, replays the native copies, and
warms the runtime before assets and sensors bind. Hard reset reuses the same
declarations; there is no separate consumable queue. Binding paths come from the
plan's world layout and environment template, not from native clone order.

Configured scenes author only prototypes before replication. Environment poses come from the clone plan:
USD replication creates frames for Kit, and OVPhysX places originals in its private import before native cloning.
OVRTX and OVStage populate their required environment frames in private USD exports, then apply the planned poses.
The SDK's CPU hierarchy computation requires USD-populated frames. Export filtering still excludes unrouted
prototypes and any destinations already materialized by USD replication.

Authored sources all receive native environment ID zero. Every world containing
a source or USD-only physics therefore imports all its declared assets as originals. Other worlds
clone their assets from a complete original world of the same composition,
using one native environment ID per destination world. This keeps a robot,
table and object able to contact one another without destination placeholders.
Only declared asset subtrees are copied; unrelated authored assets are retained.

Keep :attr:`~isaaclab.scene.InteractiveSceneCfg.filter_collisions` enabled to
isolate original worlds with USD collision groups. Native GPU physics copies additionally use
native environment-ID filtering. When :ref:`shared OVStage cloning <ov-clone-routing>` is enabled,
both backends attach to one OVStage and clone it once; these copies use the authored USD collision groups.
Native physics cloning remains the default while shared-stage cold binding lookup is slow in OVPhysX 0.6.3.
CPU has no native environment-ID filtering
in OvPhysX 0.6.3, so it imports all declared USD copies and uses collision groups.
Large overlapping original layouts can still exhaust broadphase pair capacity;
use spatially separated environments.

Compiled-stage cache
--------------------

OvPhysX 0.8 can store compiled physics stages in the cooked-collider cache
directory. Large deformable scenes can attach faster with compiled-stage
caching disabled. Set ``OvPhysxCfg(disable_compiled_stage_cache=True)`` to opt
out for a scene. The Franka cloth and soft-beam lift tasks set this option
in their ``physics=ovphysx`` presets. The default inherits the runtime mode.

The opt-out does not affect cooked-collider caching. Isaac Lab restores the
process-wide compiled-stage cache setting after submitting the attach task.
Code using the native OvPhysX API in the same process should avoid attaching
a separate stage concurrently with an Isaac Lab attach.

Deformable limitations
----------------------

OvPhysX deformables currently require every body matched by one
:class:`~isaaclab.assets.DeformableObject` to have the same number of simulation
nodes. Initialization raises an error for mixed node counts instead of exposing
padded state that would produce incorrect reductions.

Deformable scenes also require full-stage materialization. Startup cost therefore
grows with the number of authored environments. Use this path for small validation
scenes; training-scale workloads with thousands of environments are not currently
supported. Deformable bodies are not supported by the heterogeneous fast-path
cloner.

.. _ovphysx-native-access:

Native access
-------------

Use native access when the shared asset and sensor APIs do not expose the data
or operation you need. Reuse an Isaac Lab-owned handle when its selection matches;
create raw access only for additional capabilities. Native writes can bypass Isaac
Lab's caches and validation, so follow the ownership and synchronization rules below.

Mental model
~~~~~~~~~~~~

OvPhysX exchanges simulation data through queries and read/write sessions.
``PhysX.query`` selects the objects of one ``SimObjectType``; ``PhysX.read`` and
``PhysX.write`` open a session over a query that hands out one column per
attribute, with rows in the engine's order. A rigid-body pose, for example, is a
``position`` column plus an ``orientation`` column. Isaac Lab optionally wraps
this in :class:`~isaaclab_ov.sim.views.OvPhysxView`, which keeps the queries,
maps the engine's rows to Isaac Lab's instance order, and exposes packed,
string-keyed tensors such as ``rigid_body_pose`` behind guarded reads and writes.

Lifecycle prerequisite
~~~~~~~~~~~~~~~~~~~~~~

Create queries and views only after the OvPhysX simulation has initialized and reset,
when its native runtime is live. A stage reload, a reset path that rebuilds the
stage or runtime, and manager teardown invalidate all existing queries and
views. Reacquire them afterwards.

Get the active OvPhysX handle from the manager after the lifecycle prerequisite:

.. code-block:: python

   physx = sim.backend_manager.get_physx_instance()
   if physx is None:
       raise RuntimeError("OvPhysX has not been constructed; initialize and reset the simulation first.")

A non-``None`` handle proves only that the manager constructed an OvPhysX instance; it is not a
readiness predicate for the current simulation context. Manager teardown releases the instance
and clears this handle. Initialize and reset the current context before access, and always
reacquire the handle before creating new queries or views.

Reuse Isaac Lab-owned access
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reuse the convenience view already owned by an Isaac Lab asset when its
selection matches:

.. code-block:: python

   object_view = scene["object"].root_view
   poses = object_view.get_attribute("rigid_body_pose")

Create raw access
~~~~~~~~~~~~~~~~~

Open a raw query when the desired selection or attribute is not already owned by
an Isaac Lab asset. The following example reads the poses of the matched rigid
bodies and zeroes their linear velocities. Column arrays are valid only inside
their session, so copy the values you keep:

.. code-block:: python

   import warp as wp
   from ovphysx.types import SimObjectType

   from isaaclab_ov.sim.views import OvPhysxView

   OvPhysxView.flush(physx)  # finish the writes made through Isaac Lab views
   with physx.query(SimObjectType.RIGID_BODY, pattern="/World/envs/env_*/Object").wait() as query:
       with physx.read(query, ["position", "orientation"]).wait() as result:
           while (group := result.fetch_next().wait()) is not None:
               for tensor in group.tensors:
                   print(tensor.shape, tensor.dtype, tensor.device)
       with physx.write(query, ["linearVelocity"]).wait() as session:
           while (group := session.fetch_next().wait()) is not None:
               if not group.tensors:
                   continue
               device = group.tensors[0].device
               for tensor in group.tensors:
                   tensor.zero_()  # fill in place, on the device the column lives on
               if device.is_cuda:
                   with wp.ScopedDevice(device):
                       stream = wp.get_stream(device)
                       session.commit(group, cuda_stream=int(stream.cuda_stream or 1)).wait()
               else:
                   session.commit(group).wait()
   physx.wait_all()  # collect the releases submitted by the with blocks
   OvPhysxView.invalidate(physx)  # Isaac Lab views read again after this write

Inspect each column's ``shape``, ``dtype`` and ``device`` instead of assuming
them: one session can return CPU and GPU columns, and another attribute can have
a different scalar type, layout, or write permission. Rows follow the engine's
order, not Isaac Lab's environment order; resolve a group's ``prim_list``,
``prim_offset`` and ``prim_count`` through ``query.dictionary`` before matching
rows to environments. On a rotational joint axis, OvPhysX reports joint
positions, velocities, targets and limits in degrees, while Isaac Lab tensors use
radians.

For a new selection, construct :class:`~isaaclab_ov.sim.views.OvPhysxView`
with the native runtime and an fnmatch glob pattern:

.. code-block:: python

   from isaaclab_ov.sim.views import OvPhysxView

   view = OvPhysxView(
       physx,
       pattern="/World/envs/env_*/Object",
       device=sim.backend_manager.get_device(),
   )
   try:
       if view.try_binding_for("rigid_body_pose") is not None:
           poses = view.get_attribute("rigid_body_pose")
           view.set_attribute("rigid_body_pose", poses)
           view.read_into("rigid_body_pose", poses)
   finally:
       view.close()

``try_binding_for`` creates the view's handle for an attribute and returns
``None`` when the attribute does not apply to the selected prims. ``binding_for``
returns the same handle, with ``shape``, ``count``, ``device``, ``read`` and
``write``, for callers that manage their own buffers.

Read/write semantics
~~~~~~~~~~~~~~~~~~~~

A view handle's ``read(buffer)`` fills a caller-owned buffer, while
``write(buffer)`` applies one to the simulation, optionally only to the instances
that ``indices`` or ``mask`` select. Editing a local buffer alone does not change
the simulation. The guarded
:meth:`~isaaclab_ov.sim.views.OvPhysxView.get_attribute`,
:meth:`~isaaclab_ov.sim.views.OvPhysxView.read_into`, and
:meth:`~isaaclab_ov.sim.views.OvPhysxView.set_attribute` paths provide the
same pull/push boundary while validating the buffer's size, scalar type,
device, and the attribute's write permission.

Between two changes of the simulated state, the reads that a view makes on one
object type share one read session, and its writes share one write session. The
physics manager calls :meth:`~isaaclab_ov.sim.views.OvPhysxView.flush` before
each step, which finishes the open writes, and
:meth:`~isaaclab_ov.sim.views.OvPhysxView.invalidate` after it, so the next read
returns the new state. A write on a GPU scene is
committed on the current Warp stream, and a failed commit raises at the latest
in the next ``flush``. A write that OvPhysX refuses for single rows, such as a
velocity on a kinematic body in a CPU scene or a joint limit on an axis authored
without one, raises one :class:`UserWarning`, and the other rows are written.

On a GPU scene, a state tensor that is read into the same buffer at every step,
and a command or reset tensor that is written from the same buffer, is recorded
once as a CUDA graph and replayed with one launch from then on. This removes most
of the per-call cost of a session. Keep such buffers alive and reuse them: a
recording belongs to its buffer, and a view keeps at most a few of them per
tensor. Recordings end when the set of simulated objects changes
(:meth:`~isaaclab_ov.sim.views.OvPhysxView.invalidate` with ``structure=True``)
and are made again on the following calls. Set
:attr:`~isaaclab_ov.physics.OvPhysxCfg.use_cuda_graph` to ``False`` to exchange
all data through sessions; this is also what happens on a CPU scene, and where
the driver refuses CUDA graph capture.

Ownership, synchronization, and invalidation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Allocate buffers on the device of the view handle (``binding.device``) with its
``shape`` and scalar type. State tensors normally use the simulation device, while
some property tensors are CPU-only. :class:`~isaaclab_ov.sim.views.OvPhysxView`
validates these requirements and can reinterpret supported flat scalar layouts
as structured Warp values, but it does not move data between CPU and GPU.

Use ``try_binding_for`` when a tensor type might not apply to the selected
prims. Reacquire raw queries and convenience views after reset paths that
rebuild the stage or runtime, or after teardown. Close raw queries and sessions
and custom views when they are no longer needed. Manager teardown closes tracked
``OvPhysxView`` instances before releasing the runtime, but explicit cleanup
releases their queries sooner in a long-lived simulation.

Authoritative references
~~~~~~~~~~~~~~~~~~~~~~~~

The generated Isaac Lab reference for
:class:`~isaaclab_ov.sim.views.OvPhysxView` documents the convenience
view. The repository metadata pins OvPhysX to a version but does not provide
a versioned official OvPhysX documentation URL, so inspect the installed
``ovphysx`` package and the shape, dtype and device of the columns at runtime.

.. _status-and-follow-up:

Where to go next
----------------

* :doc:`/source/isaaclab/environments` — tasks and backend presets.
* :ref:`backend-architecture` — shared factories and resource ownership.
* :doc:`/source/concepts/scene_data_providers` — shared scene data for renderers and visualizers.
