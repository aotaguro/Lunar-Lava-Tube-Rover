import math
import random

from camera_sensor import CameraSensor
from lidar import LidarSensor
from navigator import Navigator
from odometry import Odometry
from pose_estimator import createPoseEstimator
from rover import Rover


# runs the rover with a fixed time step, with or without a window
class Simulation:

    def __init__(
        self,
        world,
        settings,
        seed=0,
        startPose=(0, 0, math.pi / 2),
        loader=None,
        withCamera=False
    ):

        self.world = world
        self.settings = settings
        self.time = 0.0
        self.scanNumber = 0

        # each error source has its own random numbers, so runs with the same
        # seed stay comparable when another setting is changed
        def randomFor(name):
            return random.Random(str(seed) + name)

        self.rover = Rover(world.render, loader, settings, *startPose)
        self.odometry = Odometry(settings, randomFor("odometry"))
        self.lidar = LidarSensor(self.rover, world, settings, randomFor("lidar"))
        self.camera = CameraSensor(self.rover, world, settings, randomFor("camera"))

        self.navigators = [
            self.createNavigator(
                self.lidar,
                startPose,
                self.camera if settings.useBackupSensor else None
            )
        ]

        if withCamera:
            self.navigators.append(
                self.createNavigator(self.camera, startPose)
            )

        self.active = self.navigators[0]

        # results
        self.collisions = 0
        self.touching = False
        self.trace = []

    def createNavigator(self, sensor, startPose, backupSensor=None):

        return Navigator(
            self.settings,
            sensor,
            createPoseEstimator(
                self.settings.poseMode,
                startPose,
                self.rover
            ),
            self.world.getBounds(),
            backupSensor
        )

    def isEventActive(self, event):

        return (
            event is not None and
            event[0] <= self.time < event[0] + event[1]
        )

    # order of one step: move, measure the move, then scan, correct, map, plan
    def step(self):

        dt = self.settings.timeStep

        wheelDistance, turn = self.active.getCommand(dt)

        # the true rover slips, the encoders only see the wheels turning
        trueDistance = self.odometry.applySlip(
            wheelDistance,
            self.isEventActive(self.settings.slipEvent)
        )

        before = self.rover.heading
        moved = self.rover.move(trueDistance, turn, self.world)

        # count a long scrape along a wall as one collision
        if not moved and not self.touching:
            self.collisions += 1

        self.touching = not moved

        distance, measuredTurn = self.odometry.read(
            wheelDistance,
            self.rover.heading - before,
            dt
        )

        for navigator in self.navigators:
            navigator.predict(distance, measuredTurn)

        self.time += dt

        if self.time + 1e-9 >= self.scanNumber * self.settings.scanPeriod:

            self.scanNumber += 1
            self.lidar.failed = self.isEventActive(self.settings.lidarOutage)

            for navigator in self.navigators:
                navigator.sense(self.time)

            self.active.plan()
            self.recordError()

    # compare the estimated pose with the true pose, only for the results
    def recordError(self):

        trueX, trueY, trueHeading = self.rover.getTruePose()
        x, y, heading = self.active.estimator.getPose()

        self.trace.append((
            round(self.time, 3),
            round(self.rover.distanceDriven, 3),
            math.hypot(x - trueX, y - trueY),
            abs(math.degrees(math.atan2(
                math.sin(heading - trueHeading),
                math.cos(heading - trueHeading)
            )))
        ))

    # run until the rover says it is done or time runs out
    def run(self):

        while (
            not self.active.finished
            and self.time < self.settings.timeLimit
        ):
            self.step()
