import math

import numpy as np

from sim.settings import COMPACT, WIDE


# rotation for a rover facing yaw while standing on tilted ground
# pitch is positive nose up and roll is positive left side up
# body axes are x forward, y left and z up
def getRotation(yaw, pitch=0.0, roll=0.0):

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    return np.array([
        [cy * cp, -sy * cr - cy * sp * sr, sy * sr - cy * sp * cr],
        [sy * cp, cy * cr - sy * sp * sr, -cy * sr - sy * sp * cr],
        [sp, cp * sr, cp * cr]
    ])


# yaw, pitch and roll of a rotation made by getRotation
def getAngles(rotation):

    return (
        math.atan2(rotation[1, 0], rotation[0, 0]),
        math.asin(max(-1.0, min(1.0, rotation[2, 0]))),
        math.atan2(rotation[2, 1], rotation[2, 2])
    )


# keep an angle between -180 and 180 degrees
def wrap(angle):

    return math.atan2(math.sin(angle), math.cos(angle))


# true state of the rover, the navigation code must never read this
# the rover follows the ground, but wheel forces are not simulated
class Rover:

    # largest bump one wheel can climb, and how far one spring can reach
    WHEEL_CLIMB = 0.35
    SPRING_TRAVEL = 0.45

    # steepest ground the legs still accept, in degrees
    MAX_TILT = 32

    def __init__(self, world, settings, x=0.0, y=0.0, yaw=math.pi / 2):

        self.world = world
        self.settings = settings
        self.stance = WIDE

        self.distanceDriven = 0.0
        self.collisions = 0
        self.touching = False

        # times a leg felt no ground under its wheel and pulled back
        self.edgeStops = 0

        # set to text when the rover falls or tips over, which ends the run
        self.lost = None

        # the start must be somewhere inside the cave
        floor, ceiling = world.getFloorAndCeiling(x, y)
        self.x, self.y, self.yaw = x, y, yaw
        self.z = floor
        self.pitch = self.roll = 0.0

        support = self.getSupport(x, y, yaw, self.stance)

        if support is None:
            raise RuntimeError("The rover does not fit at the start point")

        self.z, self.pitch, self.roll, self.wheels = support

        if self.isBodyTouching(*self.getPose(), self.stance):
            raise RuntimeError("The rover touches the cave at the start point")

    def getPose(self):

        return self.x, self.y, self.z, self.yaw, self.pitch, self.roll

    # position of the ground point under the rover, and its rotation
    def getTruePose(self):

        return (
            getRotation(self.yaw, self.pitch, self.roll),
            np.array([self.x, self.y, self.z])
        )

    # find how the rover would stand somewhere from the floor under each wheel
    def getSupport(self, x, y, yaw, stance):

        # wheel centers are a little inside the outer size of the rover
        forward = stance.length / 2 - 0.25
        side = stance.width / 2 - 0.12
        cosine, sine = math.cos(yaw), math.sin(yaw)

        wheels = []

        for a, b in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:

            height = self.world.getFloor(
                x + cosine * a * forward - sine * b * side,
                y + sine * a * forward + cosine * b * side,
                self.z + 1.0
            )

            if height is None:
                return None

            wheels.append(height)

        frontLeft, frontRight, backLeft, backRight = wheels

        pitch = math.atan2(
            (frontLeft + frontRight - backLeft - backRight) / 2,
            2 * forward
        )
        roll = math.atan2(
            (frontLeft + backLeft - frontRight - backRight) / 2,
            2 * side
        )

        return sum(wheels) / 4, pitch, roll, wheels

    # how badly the rover stands, above 1 means a leg is over a hole
    # or the ground is too steep
    def getStrain(self, wheels, pitch, roll):

        uneven = abs(wheels[0] + wheels[3] - wheels[1] - wheels[2]) / 2

        return max(
            uneven / self.WHEEL_CLIMB,
            abs(math.degrees(pitch)) / self.MAX_TILT,
            abs(math.degrees(roll)) / self.MAX_TILT
        )

    # check the body box against the true cave, this is a physical contact
    def isBodyTouching(self, x, y, z, yaw, pitch, roll, stance):

        rotation = getRotation(yaw, pitch, roll)

        corners = np.array([
            (a * stance.length / 2, b * stance.width / 2, height)
            for height in (stance.clearance, stance.height)
            for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        ]) @ rotation.T + np.array([x, y, z])

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 6), (1, 7), (2, 4), (3, 5)
        ]

        return any(
            self.world.isLineBlocked(corners[a], corners[b])
            for a, b in edges
        )

    # returns False if something stopped the rover
    def move(self, distance, turn, stance=None):

        stance = stance or self.stance
        middle = self.yaw + turn / 2
        flat = distance * math.cos(self.pitch)

        x = self.x + math.cos(middle) * flat
        y = self.y + math.sin(middle) * flat
        yaw = self.yaw + turn

        support = self.getSupport(x, y, yaw, stance)
        stopped = support is None

        if not stopped:

            z, pitch, roll, wheels = support

            # every leg feels the ground before it puts weight on it
            # moves that make the rover stand straighter are always fine
            strain = self.getStrain(wheels, pitch, roll)

            if strain > 1 and strain > self.getStrain(
                self.wheels,
                self.pitch,
                self.roll
            ):
                self.edgeStops += 1
                return False

            # a wheel against something too tall to climb
            # a leg hanging in a hole can be lifted back to the others
            # changing the stance moves the wheels, so it is not checked then
            if stance is self.stance:

                stopped = any(
                    new - max(old, self.z) > self.WHEEL_CLIMB
                    for new, old in zip(wheels, self.wheels)
                )

            stopped = stopped or self.isBodyTouching(
                x, y, z, yaw, pitch, roll, stance
            )

        if stopped:

            # count a long scrape along a wall as one collision
            if not self.touching:
                self.collisions += 1

            self.touching = True
            return False

        # the wheels are not on one plane when one of them hangs over a hole
        twist = abs(wheels[0] + wheels[3] - wheels[1] - wheels[2]) / 4

        if twist > self.SPRING_TRAVEL or min(wheels) < max(wheels) - 1.6:
            self.lost = "wheel fell into a hole"

        elif abs(math.degrees(roll)) > stance.getTipAngle():
            self.lost = "tipped over"

        self.touching = False
        self.distanceDriven += abs(distance)
        self.stance = stance
        self.x, self.y, self.yaw = x, y, yaw
        self.z, self.pitch, self.roll = z, pitch, roll
        self.wheels = wheels

        return True

    def setCompact(self, compact):

        return self.move(0.0, 0.0, COMPACT if compact else WIDE)


# wheel encoder and IMU readings with errors
class Odometry:

    def __init__(self, settings, random):

        self.random = random
        self.settings = settings

        # these errors stay the same for a whole run, so they build up over time
        self.scale = 1 + random.normal(0, settings.encoderScaleError)
        self.bias = math.radians(random.normal(0, settings.gyroBias))
        self.tiltBias = np.radians(random.normal(0, settings.tiltBias, 2))

    # how far the rover really moves when the wheels turn this far
    # driving uphill slips more
    def applySlip(self, wheelDistance, pitch, slipEventActive):

        settings = self.settings

        if slipEventActive:
            slip = settings.slipEventAmount
        else:
            uphill = max(0.0, math.sin(pitch) * np.sign(wheelDistance))
            slip = self.random.normal(
                settings.slipMean + settings.slipUphill * uphill,
                settings.slipNoise
            )

        return wheelDistance * (1 - slip)

    # encoders measure the wheels and the gyro measures the real turn
    # gravity gives pitch and roll, so those two do not drift
    def read(self, wheelDistance, trueTurn, pitch, roll, dt):

        settings = self.settings

        # random error grows with the square root of distance and time,
        # so it does not depend on the size of the time step
        distance = wheelDistance * self.scale + self.random.normal(
            0,
            settings.encoderNoise * math.sqrt(abs(wheelDistance))
        )

        turn = trueTurn + self.bias * dt + self.random.normal(
            0,
            math.radians(settings.gyroNoise) * math.sqrt(dt)
        )

        tilt = self.tiltBias + np.radians(
            self.random.normal(0, settings.tiltNoise, 2)
        )

        return distance, turn, pitch + tilt[0], roll + tilt[1]
