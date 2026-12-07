#ifndef LEG_INTERLOCK_H
#define LEG_INTERLOCK_H

/* Shared coordinator, 12 angles in radians: left then right, yaw, hip roll,
 * hip pitch, knee, ankle pitch, ankle roll. Call before dispatching either
 * leg's setpoints, using a synchronized, fresh encoder snapshot from BOTH legs.
 * Caller bounds tracking, synchronization, transport delay and stopping travel
 * by error_rad for each joint and supplies its unchanged calibrated limits.
 * A zero return inhibits dispatch for both legs; output is then unusable.
 * Holding a setpoint alone does not brake a freely moving or unpowered joint.
 */
int leg_interlock(const double measured[12], const double target[12],
                  const double error_rad[12], const double lower[12],
                  const double upper[12], int feedback_valid,
                  double accepted[12]);
#endif
