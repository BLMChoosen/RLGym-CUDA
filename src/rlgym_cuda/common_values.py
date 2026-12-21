"""Rocket League / RocketSim-CUDA constants and boost-pad mappings."""

from __future__ import annotations

from typing import Tuple

# Field dimensions (Unreal Units, 1 uu = 1 cm)
SIDE_WALL_X: float = 4096.0
BACK_WALL_Y: float = 5120.0
CEILING_Z: float = 2044.0
ARENA_HEIGHT: float = 2048.0
BACK_NET_Y: float = 6000.0
FIELD_BOUNDING_BOX_SIZE: float = 8064.0
CORNER_CATHETUS_LENGTH: float = 1152.0
RAMP_HEIGHT: float = 256.0

# Goal dimensions & locations
GOAL_HEIGHT: float = 642.775
GOAL_WIDTH: float = 1785.6
GOAL_CENTER_TO_POST: float = 892.755
GOAL_THRESHOLD: float = 5215.5

ORANGE_GOAL_CENTER: Tuple[float, float, float] = (0.0, BACK_WALL_Y, GOAL_HEIGHT / 2.0)
BLUE_GOAL_CENTER: Tuple[float, float, float] = (0.0, -BACK_WALL_Y, GOAL_HEIGHT / 2.0)

ORANGE_GOAL_BACK: Tuple[float, float, float] = (0.0, BACK_NET_Y, GOAL_HEIGHT / 2.0)
BLUE_GOAL_BACK: Tuple[float, float, float] = (0.0, -BACK_NET_Y, GOAL_HEIGHT / 2.0)

ORANGE_GOAL_TOP_LEFT: Tuple[float, float, float] = (GOAL_CENTER_TO_POST, BACK_WALL_Y, GOAL_HEIGHT)
BLUE_GOAL_TOP_LEFT: Tuple[float, float, float] = (-GOAL_CENTER_TO_POST, -BACK_WALL_Y, GOAL_HEIGHT)

ORANGE_GOAL_TOP_RIGHT: Tuple[float, float, float] = (-GOAL_CENTER_TO_POST, BACK_WALL_Y, GOAL_HEIGHT)
BLUE_GOAL_TOP_RIGHT: Tuple[float, float, float] = (GOAL_CENTER_TO_POST, -BACK_WALL_Y, GOAL_HEIGHT)

ORANGE_GOAL_BOTTOM_LEFT: Tuple[float, float, float] = (GOAL_CENTER_TO_POST, BACK_WALL_Y, 0.0)
BLUE_GOAL_BOTTOM_LEFT: Tuple[float, float, float] = (-GOAL_CENTER_TO_POST, -BACK_WALL_Y, 0.0)

ORANGE_GOAL_BOTTOM_RIGHT: Tuple[float, float, float] = (-GOAL_CENTER_TO_POST, BACK_WALL_Y, 0.0)
BLUE_GOAL_BOTTOM_RIGHT: Tuple[float, float, float] = (GOAL_CENTER_TO_POST, -BACK_WALL_Y, 0.0)

ORANGE_FIELD_TOP_LEFT: Tuple[float, float, float] = (SIDE_WALL_X, BACK_WALL_Y, CEILING_Z)
BLUE_FIELD_TOP_LEFT: Tuple[float, float, float] = (-SIDE_WALL_X, -BACK_WALL_Y, CEILING_Z)

ORANGE_FIELD_TOP_RIGHT: Tuple[float, float, float] = (-SIDE_WALL_X, BACK_WALL_Y, CEILING_Z)
BLUE_FIELD_TOP_RIGHT: Tuple[float, float, float] = (SIDE_WALL_X, -BACK_WALL_Y, CEILING_Z)

ORANGE_FIELD_BOTTOM_LEFT: Tuple[float, float, float] = (SIDE_WALL_X, BACK_WALL_Y, 0.0)
BLUE_FIELD_BOTTOM_LEFT: Tuple[float, float, float] = (-SIDE_WALL_X, -BACK_WALL_Y, 0.0)

ORANGE_FIELD_BOTTOM_RIGHT: Tuple[float, float, float] = (-SIDE_WALL_X, BACK_WALL_Y, 0.0)
BLUE_FIELD_BOTTOM_RIGHT: Tuple[float, float, float] = (SIDE_WALL_X, -BACK_WALL_Y, 0.0)

# Physics & timing
TICKS_PER_SECOND: int = 120
DELTA_TIME: float = 1.0 / TICKS_PER_SECOND
GRAVITY: float = 650.0
CAR_MASS: float = 180.0
BALL_MASS: float = 30.0
BALL_RADIUS: float = 91.25
BALL_RESTING_HEIGHT: float = 93.15
CAR_RESTING_Z: float = 17.0
UNREAL_UNITS_PER_METER: float = 100.0

CAR_MAX_SPEED: float = 2300.0
BALL_MAX_SPEED: float = 6000.0
SUPERSONIC_THRESHOLD: float = 2200.0
CAR_MAX_ANG_VEL: float = 5.5
BALL_MAX_ANG_VEL: float = 6.0

BOOST_MAX: float = 100.0
BOOST_SPAWN: float = 100.0 / 3.0
BOOST_CONSUMPTION_RATE: float = 100.0 / 3.0
BOOST_ACCELERATION: float = 2975.0 / 3.0
SMALL_PAD_RECHARGE_SECONDS: float = 4.0
BIG_PAD_RECHARGE_SECONDS: float = 10.0
SMALL_PAD_BOOST_REFILL: float = 12.0
BIG_PAD_BOOST_REFILL: float = 100.0
DEMO_RESPAWN_SECONDS: float = 3.0

DOUBLEJUMP_MAX_DELAY: float = 1.25
FLIP_TORQUE_TIME: float = 0.65
JUMP_MAX_TIME: float = 0.2

# Teams
BLUE_TEAM: int = 0
ORANGE_TEAM: int = 1

# Hitboxes
OCTANE: int = 0
DOMINUS: int = 1
PLANK: int = 2
BREAKOUT: int = 3
HYBRID: int = 4
MERC: int = 5

# Actions (RocketSimBatchedEnv / RocketSimEngine column order)
NUM_ACTIONS: int = 8
THROTTLE, STEER, PITCH, YAW, ROLL, JUMP, BOOST, HANDBRAKE = range(NUM_ACTIONS)

# Boost pads (34 standard Soccar pads)
MAX_BOOST_PADS: int = 34

# RLGym-Original BOOST_LOCATIONS (sorted by (y, x))
BOOST_LOCATIONS: Tuple[Tuple[float, float, float], ...] = (
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3310.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)

# Maps RocketSim pad index i -> RocketSim pad index of mirror pad (-x, -y, z)
ROCKETSIM_PAD_INV_PERM: Tuple[int, ...] = (
    1, 0, 5, 4, 3, 2, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23,
    22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
)

# Maps RLGym-Original pad order (0..33) -> RocketSim pad index for Blue team
BLUE_TO_RLGYM_PAD_ORDER: Tuple[int, ...] = (
    6, 7, 8, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 19,
    20, 1, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 2, 3, 31, 32, 33,
)

# Maps RLGym-Original pad order (0..33) -> RocketSim pad index for Orange team
ORANGE_TO_RLGYM_PAD_ORDER: Tuple[int, ...] = (
    33, 32, 31, 3, 2, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 1, 20,
    19, 0, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 5, 4, 8, 7, 6,
)

__all__ = [
    "ARENA_HEIGHT",
    "BACK_NET_Y",
    "BACK_WALL_Y",
    "BALL_MASS",
    "BALL_MAX_ANG_VEL",
    "BALL_MAX_SPEED",
    "BALL_RADIUS",
    "BALL_RESTING_HEIGHT",
    "BIG_PAD_BOOST_REFILL",
    "BIG_PAD_RECHARGE_SECONDS",
    "BLUE_FIELD_BOTTOM_LEFT",
    "BLUE_FIELD_BOTTOM_RIGHT",
    "BLUE_FIELD_TOP_LEFT",
    "BLUE_FIELD_TOP_RIGHT",
    "BLUE_GOAL_BACK",
    "BLUE_GOAL_BOTTOM_LEFT",
    "BLUE_GOAL_BOTTOM_RIGHT",
    "BLUE_GOAL_CENTER",
    "BLUE_GOAL_TOP_LEFT",
    "BLUE_GOAL_TOP_RIGHT",
    "BLUE_TEAM",
    "BLUE_TO_RLGYM_PAD_ORDER",
    "BOOST",
    "BOOST_ACCELERATION",
    "BOOST_CONSUMPTION_RATE",
    "BOOST_LOCATIONS",
    "BOOST_MAX",
    "BOOST_SPAWN",
    "BREAKOUT",
    "CAR_MASS",
    "CAR_MAX_ANG_VEL",
    "CAR_MAX_SPEED",
    "CAR_RESTING_Z",
    "CEILING_Z",
    "CORNER_CATHETUS_LENGTH",
    "DELTA_TIME",
    "DEMO_RESPAWN_SECONDS",
    "DOMINUS",
    "DOUBLEJUMP_MAX_DELAY",
    "FIELD_BOUNDING_BOX_SIZE",
    "FLIP_TORQUE_TIME",
    "GOAL_CENTER_TO_POST",
    "GOAL_HEIGHT",
    "GOAL_THRESHOLD",
    "GOAL_WIDTH",
    "GRAVITY",
    "HANDBRAKE",
    "HYBRID",
    "JUMP",
    "JUMP_MAX_TIME",
    "MAX_BOOST_PADS",
    "MERC",
    "NUM_ACTIONS",
    "OCTANE",
    "ORANGE_FIELD_BOTTOM_LEFT",
    "ORANGE_FIELD_BOTTOM_RIGHT",
    "ORANGE_FIELD_TOP_LEFT",
    "ORANGE_FIELD_TOP_RIGHT",
    "ORANGE_GOAL_BACK",
    "ORANGE_GOAL_BOTTOM_LEFT",
    "ORANGE_GOAL_BOTTOM_RIGHT",
    "ORANGE_GOAL_CENTER",
    "ORANGE_GOAL_TOP_LEFT",
    "ORANGE_GOAL_TOP_RIGHT",
    "ORANGE_TEAM",
    "ORANGE_TO_RLGYM_PAD_ORDER",
    "PITCH",
    "PLANK",
    "RAMP_HEIGHT",
    "ROCKETSIM_PAD_INV_PERM",
    "ROLL",
    "SIDE_WALL_X",
    "SMALL_PAD_BOOST_REFILL",
    "SMALL_PAD_RECHARGE_SECONDS",
    "STEER",
    "SUPERSONIC_THRESHOLD",
    "THROTTLE",
    "TICKS_PER_SECOND",
    "UNREAL_UNITS_PER_METER",
    "YAW",
]
