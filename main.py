import argparse
import math

from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    LineSegs,
    NodePath,
    TextNode,
    Vec4
)

from caves import CAVE_NAMES
from map_view import MapView
from settings import Settings
from simulation import Simulation
from visual_map_view import VisualMapView
from world import World


class LavaTubeSim(ShowBase):

    def __init__(self, caveName, poseMode, seed):

        ShowBase.__init__(self)

        # create world
        self.world = World(
            self.render,
            caveName
        )

        # the generated caves have no floor, so keep the background dark
        self.setBackgroundColor(0.12, 0.11, 0.1)

        # camera position
        self.disableMouse()
        self.camera.setPos(0, -30, 5)
        self.camera.lookAt(0, 0, 0)

        # lighting
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.6, 0.6, 0.6, 1))

        ambientNP = self.render.attachNewNode(ambient)
        self.render.setLight(ambientNP)

        sun = DirectionalLight("sun")
        sun.setColor(Vec4(1, 1, 1, 1))

        sunNP = self.render.attachNewNode(sun)
        sunNP.setHpr(-45, -45, 0)
        self.render.setLight(sunNP)

        # rover, sensors and navigation are all inside the simulation
        # each sensor has its own map and its own pose estimate
        self.simulation = Simulation(
            self.world,
            Settings(poseMode=poseMode),
            seed=seed,
            loader=self.loader,
            withCamera=True
        )

        self.rover = self.simulation.rover

        self.lidarNavigator, self.visualNavigator = self.simulation.navigators

        self.lidarLines = self.render.attachNewNode("LiDAR")
        self.cameraLines = self.render.attachNewNode("ForwardSensor")

        self.unusedTime = 0.0
        self.lastStatusTime = -1
        self.navigationMode = "lidar"

        self.cameraDistance = 8
        self.cameraHeight = 3.5

        # lidar slam map
        self.mapView = MapView(
            self.a2dTopRight,
            self.lidarNavigator.map
        )

        # forward facing sensor map
        self.visualMapView = VisualMapView(
            self.a2dTopLeft,
            self.visualNavigator.map
        )

        self.modeText = OnscreenText(
            text="NAVIGATION: LIDAR",
            pos=(0, 0.9),
            scale=0.05,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=True
        )

        self.controlText = OnscreenText(
            text="L = LiDAR navigation   V = Forward sensor navigation",
            pos=(0, 0.83),
            scale=0.035,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=False
        )

        self.accept(
            "l",
            self.setNavigationMode,
            ["lidar"]
        )

        self.accept(
            "v",
            self.setNavigationMode,
            ["visual"]
        )

        self.taskMgr.add(
            self.update,
            "Update"
        )

    # switch which map controls navigation
    def setNavigationMode(self, mode):

        if mode == self.navigationMode:
            return

        self.navigationMode = mode

        self.simulation.active.clearTarget()

        if mode == "visual":
            self.simulation.active = self.visualNavigator
            self.modeText.setText("NAVIGATION: FORWARD SENSOR")
        else:
            self.simulation.active = self.lidarNavigator
            self.modeText.setText("NAVIGATION: LIDAR")

        print(
            "NAVIGATION MODE:",
            mode.upper()
        )

    # draw lidar beams
    def drawLidar(self):

        self.lidarLines.removeNode()
        self.lidarLines = self.render.attachNewNode("LiDAR")

        if self.navigationMode == "lidar":
            self.drawBeams(
                self.simulation.lidar.beams,
                self.lidarLines,
                (0, 1, 0, 1)
            )

    # draw forward facing sensor beams
    def drawCameraSensor(self):

        self.cameraLines.removeNode()
        self.cameraLines = self.render.attachNewNode("ForwardSensor")

        # draw every second ray so the display stays clear
        if self.navigationMode == "visual":
            self.drawBeams(
                self.simulation.camera.beams[::2],
                self.cameraLines,
                (1, 0.75, 0, 1)
            )

    def drawBeams(self, beams, parent, color):

        lines = LineSegs()
        lines.setThickness(2)
        lines.setColor(*color)

        for start, end in beams:
            lines.moveTo(start)
            lines.drawTo(end)

        NodePath(lines.create()).reparentTo(parent)

    # print map and position status twice per second
    def printStatus(self):

        currentTime = int(self.simulation.time * 2)

        if currentTime == self.lastStatusTime:
            return

        self.lastStatusTime = currentTime

        active = self.simulation.active

        if self.simulation.trace:

            print(
                "Mode:",
                self.navigationMode,
                "Frontiers:",
                len(active.frontiers),
                "Position error:",
                round(self.simulation.trace[-1][2], 2),
                "Collisions:",
                self.simulation.collisions,
                "Finished:",
                active.finished
            )

    # update simulation
    def update(self, task):

        # the simulation always uses the same time step,
        # so the frame rate does not change the result
        self.unusedTime += min(globalClock.getDt(), 0.2)

        while self.unusedTime >= self.simulation.settings.timeStep:
            self.simulation.step()
            self.unusedTime -= self.simulation.settings.timeStep

        self.drawLidar()
        self.drawCameraSensor()

        # show both maps at the same time
        for view, navigator in [
            (self.mapView, self.lidarNavigator),
            (self.visualMapView, self.visualNavigator)
        ]:

            view.draw(
                task.time,
                navigator.estimator.getPose(),
                navigator.currentPath,
                navigator.currentTarget
            )

        # camera follows behind rover
        roverModel = self.rover.getModel()
        heading = math.radians(roverModel.getH())

        forwardX = -math.sin(heading)
        forwardY = math.cos(heading)

        self.camera.setPos(
            roverModel.getX() - forwardX * self.cameraDistance,
            roverModel.getY() - forwardY * self.cameraDistance,
            roverModel.getZ() + self.cameraHeight
        )

        self.camera.lookAt(
            roverModel.getX() + forwardX * 2,
            roverModel.getY() + forwardY * 2,
            roverModel.getZ() + 0.5
        )

        self.printStatus()

        return Task.cont


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--cave", choices=CAVE_NAMES, default="lunar_tube")
    parser.add_argument(
        "--pose",
        choices=["scan_matching", "odometry", "perfect"],
        default="scan_matching"
    )
    parser.add_argument("--seed", type=int, default=0)

    arguments = parser.parse_args()

    app = LavaTubeSim(
        arguments.cave,
        arguments.pose,
        arguments.seed
    )
    app.run()
