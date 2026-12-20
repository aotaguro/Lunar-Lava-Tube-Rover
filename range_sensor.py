import math

from panda3d.core import Point3


# one measurement the rover is allowed to see
class RangeReading:

    def __init__(self, angle, distance, hit):

        # angle is in radians, 0 is straight ahead and positive is left
        self.angle = angle
        self.distance = distance
        self.hit = hit


# idealized planar range sensor with noise
# the true pose is only used here to create the readings
class RangeSensor:

    def __init__(
        self,
        rover,
        world,
        numRays,
        fieldOfView,
        maxDistance,
        rangeNoise,
        dropoutChance,
        random
    ):

        self.rover = rover
        self.world = world
        self.numRays = numRays
        self.fieldOfView = fieldOfView
        self.maxDistance = maxDistance
        self.rangeNoise = rangeNoise
        self.dropoutChance = dropoutChance
        self.random = random

        # set to True to simulate a broken sensor
        self.failed = False

        # true beam endpoints, only used to draw the beams on screen
        self.beams = []

    # angles of every ray compared to the front of the rover
    def getAngles(self):

        # a full circle must not repeat the first ray at 360 degrees
        if self.fieldOfView >= 360:
            step = 360 / self.numRays
            first = -180
        else:
            step = self.fieldOfView / max(1, self.numRays - 1)
            first = -self.fieldOfView / 2

        return [
            math.radians(first + i * step)
            for i in range(self.numRays)
        ]

    # take one scan and return only ranges and angles
    def scan(self):

        self.beams = []
        readings = []

        x, y, heading = self.rover.getTruePose()
        start = Point3(x, y, self.world.sensorHeight)

        for angle in self.getAngles():

            # a failed sensor returns nothing
            if self.failed:
                readings.append(RangeReading(angle, self.maxDistance, False))
                continue

            end = Point3(
                x + math.cos(heading + angle) * self.maxDistance,
                y + math.sin(heading + angle) * self.maxDistance,
                self.world.sensorHeight
            )

            result = self.world.getWorld().rayTestClosest(start, end)

            hit = result.hasHit()
            distance = self.maxDistance

            if hit:
                end = result.getHitPos()
                distance = (end - start).length()

            self.beams.append((start, Point3(end)))

            # add measurement errors
            distance += self.random.gauss(0, self.rangeNoise)

            if self.random.random() < self.dropoutChance:
                hit = False

            readings.append(
                RangeReading(
                    angle,
                    max(0.0, distance) if hit else self.maxDistance,
                    hit
                )
            )

        return readings
