"""Layout of the row that describes how a ship looks to the outside world at one instant.

Ships write one row per sensing tick while they fly (spacecraft/systems.py); the sensing code reads them.
"""
(T, X, Y, Z, VX, VY, VZ, AX, AY, AZ, SUN, IR_BODY, IR_PLUME, FRONT, SIDE, PANELS, OPTICAL, INFRARED, RADAR_P, RADAR_D,
 LISTENER, RADIO_P, RADIO_ON, DISH, LASER_P, LASER_D, JAM_P, STEADY) = range(28)
SIZE = 28
SENSE = 60.0   # s between looks
