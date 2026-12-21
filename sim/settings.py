import math


# one way the legs can be set, all sizes are in meters
# these sizes are design assumptions, not measurements of a built rover
class Stance:

    def __init__(self, name, width, length, clearance, height, massHeight):

        self.name = name

        # distance between the outer sides of the wheels
        self.width = width
        self.length = length

        # gap under the body, and the height of the top of the body
        self.clearance = clearance
        self.height = height

        # height of the center of mass
        self.massHeight = massHeight

    # sideways tilt where the rover starts to tip over
    def getTipAngle(self):

        return math.degrees(math.atan2(self.width / 2, self.massHeight))


WIDE = Stance("wide", 2.2, 2.4, 0.6, 1.5, 0.8)
COMPACT = Stance("compact", 1.3, 2.8, 0.35, 1.1, 0.55)


# every number used by the simulation is kept here so one setting can be changed at a time
# 1 simulation unit = 1 meter, and all times are in seconds
class Settings:

    def __init__(self, **changes):

        # driving (kinematic, no wheel forces are simulated)
        self.speed = 1.0
        self.turnRate = 45.0

        # slower with a camera, so pictures in a row overlap enough
        self.cameraTurnRate = 20.0

        # if False the rover always stays in the wide stance
        self.canChangeStance = True

        # simulation timing
        self.timeStep = 0.1
        self.scanPeriod = 0.5
        self.timeLimit = 1500.0

        # "lidar" or "camera"
        self.sensor = "lidar"

        # 3D lidar
        self.beams = 16
        self.raysPerBeam = 180
        self.fieldOfView = 360.0
        self.maxRange = 25.0
        self.rangeNoise = 0.03
        self.dropoutChance = 0.01

        # stereo camera, brightness 1 is full headlights and 0 is off
        self.imageWidth = 640
        self.imageHeight = 480
        self.cameraView = 80.0
        self.cameraPitch = -20.0
        self.stereoBaseline = 0.4
        self.cameraRange = 9.0
        self.headlights = 1.0
        self.imageNoise = 2.5

        # map, cells are square on the ground and half as tall
        self.cellSize = 0.5

        # what counts as safe ground
        self.maxSlope = 25.0
        self.maxStep = 0.3

        # extra gap kept around the rover
        self.clearance = 0.25

        # odometry errors (assumed values, not from a datasheet)
        self.encoderScaleError = 0.02
        self.encoderNoise = 0.02
        self.slipMean = 0.03
        self.slipNoise = 0.02
        self.slipUphill = 0.2
        self.gyroBias = 0.03
        self.gyroNoise = 0.05
        self.tiltBias = 0.2
        self.tiltNoise = 0.3

        # "slam", "slam_no_loops", "odometry" or "perfect"
        self.poseMode = "slam"

        # "depth", "deepest" or "nearest"
        self.frontierRule = "depth"

        # failure tests, (start time, duration) or None
        self.lidarOutage = None
        self.slipEvent = None
        self.slipEventAmount = 0.6

        for name, value in changes.items():

            if not hasattr(self, name):
                raise ValueError("Unknown setting: " + name)

            setattr(self, name, value)
