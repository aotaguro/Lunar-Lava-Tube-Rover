import math


# every number used by the simulation is kept here so one setting can be changed at a time
# 1 simulation unit = 1 meter, and all times are in seconds
class Settings:

    def __init__(self, **changes):

        # rover body (kinematic box, no wheel forces are simulated)
        self.bodyWidth = 1.5
        self.bodyLength = 2.5
        self.speed = 2.0
        self.turnRate = 90.0

        # simulation timing
        self.timeStep = 0.05
        self.scanPeriod = 0.2
        self.timeLimit = 900.0

        # range sensor
        self.numRays = 72
        self.fieldOfView = 360.0
        self.maxDistance = 25.0
        self.rangeNoise = 0.03
        self.dropoutChance = 0.01

        # occupancy grid
        self.cellSize = 0.5

        # extra gap kept between the rover and anything not seen to be free
        self.clearance = 0.25

        # odometry errors (assumed values, not from a datasheet)
        self.encoderScaleError = 0.02
        self.encoderNoise = 0.02
        self.slipMean = 0.03
        self.slipNoise = 0.02
        self.gyroBias = 0.03
        self.gyroNoise = 0.05

        # "scan_matching", "odometry" or "perfect"
        self.poseMode = "scan_matching"

        # "depth", "deepest" or "nearest"
        self.frontierRule = "depth"

        # failure tests, (start time, duration) or None
        self.lidarOutage = None
        self.slipEvent = None
        self.slipEventAmount = 0.6
        self.useBackupSensor = False

        for name, value in changes.items():

            if not hasattr(self, name):
                raise ValueError("Unknown setting: " + name)

            setattr(self, name, value)

    # circle that contains the whole rover at every heading
    def getBodyRadius(self):

        return math.hypot(
            self.bodyWidth,
            self.bodyLength
        ) / 2

    # distance the planner keeps between rover center and non-free cells
    # 1.5 cells covers rounding the rover and the obstacle to grid cells
    def getPlanningRadius(self):

        return (
            self.getBodyRadius() +
            1.5 * self.cellSize +
            self.clearance
        )


# settings of the forward facing sensor (the old "camera" mode)
FORWARD_SENSOR = {
    "numRays": 45,
    "fieldOfView": 80.0,
    "maxDistance": 18.0
}
