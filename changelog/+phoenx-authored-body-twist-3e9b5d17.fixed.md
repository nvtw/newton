Fix `SolverPhoenX` construction discarding body velocities authored on the model (for example via `ModelBuilder.body_qd`) when the model has joints; bodies no longer start at rest.
