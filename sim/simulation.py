import math
import zlib

import numpy as np

from sim.navigator import Navigator
from sim.rover import Odometry, Rover, getAngles, wrap
from sim.sensors import Lidar, StereoCamera
from sim.slam import LidarSlam, PerfectPose, PoseEstimator
from sim.visual_slam import VisualSlam


# runs the rover with a fixed time step, with or without a window
class Simulation:

    def __init__(
        self,
        world,
        settings,
        seed=0,
        start=(0.0, 0.0, math.pi / 2),
        window=None
    ):

        self.world = world
        self.settings = settings
        self.seed = seed
        self.window = window
        self.time = 0.0
        self.blindSince = 0.0
        self.scanNumber = 0

        self.rover = Rover(world, settings, *start)
        self.odometry = Odometry(settings, self.createRandom("odometry"))
        self.lidar = None
        self.camera = None

        self.navigator = Navigator(
            settings,
            *self.createSensor(settings.sensor, *self.rover.getTruePose()),
            world.getBounds()
        )

        # true and estimated positions, only for the results and drawing
        self.trace = []
        self.truePath = []
        self.estimatedPath = []

    # each error source has its own random numbers, so runs with the same
    # seed stay comparable when another setting is changed
    def createRandom(self, name):

        return np.random.default_rng([self.seed, zlib.crc32(name.encode())])

    # make a sensor and the position method that goes with it
    def createSensor(self, kind, rotation, position):

        settings = self.settings

        if kind == "camera":

            sensor = self.camera = StereoCamera(
                self.rover,
                self.world,
                settings,
                self.createRandom("camera"),
                self.window
            )

        else:

            sensor = self.lidar = Lidar(
                self.rover,
                self.world,
                settings,
                self.createRandom("lidar")
            )

        if settings.poseMode == "perfect":
            return sensor, PerfectPose(self.rover)

        if settings.poseMode == "odometry":
            return sensor, PoseEstimator(rotation, position)

        closeLoops = settings.poseMode == "slam"

        if kind == "camera":
            return sensor, VisualSlam(rotation, position, sensor, closeLoops)

        return sensor, LidarSlam(rotation, position, closeLoops)

    # let the rover use the camera when the lidar breaks
    def addBackupCamera(self):

        self.navigator.createBackup = (
            lambda rotation, position:
            self.createSensor("camera", rotation, position)
        )

    def isEventActive(self, event):

        return (
            event is not None and
            event[0] <= self.time < event[0] + event[1]
        )

    # order of one step: move, measure the move, then scan, correct, map, plan
    def step(self):

        dt = self.settings.timeStep
        navigator, rover = self.navigator, self.rover

        # the legs move when the plan needs another stance
        if navigator.stance is not rover.stance:

            if not rover.move(0.0, 0.0, navigator.stance):
                navigator.handleStanceBlocked(rover.stance)

        wheelDistance, turn = navigator.getCommand(dt)

        # the true rover slips, the encoders only see the wheels turning
        trueDistance = self.odometry.applySlip(
            wheelDistance,
            rover.pitch,
            self.isEventActive(self.settings.slipEvent)
        )

        before = rover.yaw

        if wheelDistance or turn:

            # wheels pushing against something stall, so they do not turn
            # either and the motors notice it
            touches = rover.collisions

            if not rover.move(trueDistance, turn):
                navigator.handleBump(
                    wheelDistance,
                    rover.collisions > touches,
                    turn
                )
                wheelDistance = 0.0

        navigator.predict(*self.odometry.read(
            wheelDistance,
            rover.yaw - before,
            rover.pitch,
            rover.roll,
            dt
        ))

        self.time += dt

        if self.time + 1e-9 >= self.scanNumber * self.settings.scanPeriod:

            self.scanNumber += 1

            if self.lidar is not None:
                self.lidar.failed = self.isEventActive(
                    self.settings.lidarOutage
                )

            navigator.sense(self.time)
            navigator.plan(self.time)
            self.recordError()

    # compare the estimated pose with the true pose, only for the results
    def recordError(self):

        rotation, position = self.navigator.estimator.getPose()
        trueRotation, truePosition = self.rover.getTruePose()
        gap = position - truePosition

        angles = [
            math.degrees(abs(wrap(a - b)))
            for a, b in zip(getAngles(rotation), getAngles(trueRotation))
        ]

        self.truePath.append(truePosition)
        self.estimatedPath.append(position)

        self.trace.append((
            round(self.time, 3),
            round(self.rover.distanceDriven, 3),
            float(np.linalg.norm(gap)),
            float(abs(gap[2])),
            angles[0],
            max(angles[1:])
        ))

    def isDone(self):

        # a rover that cannot see waits a while, then the mission is over
        if not self.navigator.stopped:
            self.blindSince = self.time

        return (
            self.time - self.blindSince > 200 or
            self.navigator.finished
            or self.rover.lost is not None
            or self.time >= self.settings.timeLimit
        )

    # run until the rover says it is done, is lost, or time runs out
    def run(self):

        while not self.isDone():
            self.step()
