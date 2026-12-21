import math

import numpy as np
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AntialiasAttrib,
    CardMaker,
    GeomNode,
    LineSegs,
    NodePath,
    TextNode,
    Texture
)

from sim.drawing import (
    CAVE_SHADER,
    RoverModel,
    createBox,
    createBoxes,
    createColorGeom
)
from sim.mapping import HAZARD, SAFE
from sim.rover import getRotation


SAFE_COLOR = (0.10, 0.72, 0.55)
HAZARD_COLOR = (0.93, 0.24, 0.20)
WALL_COLOR = (0.42, 0.50, 0.66)
TRUE_COLOR = (0.35, 0.65, 1.0, 1)
ESTIMATE_COLOR = (1.0, 0.55, 0.15, 1)
PLAN_COLOR = (1.0, 1.0, 1.0, 1)
GOAL_COLOR = (1.0, 0.85, 0.2, 1)


# window with the cave, the rover's 3D map and the rover's own sensor
class Viewer(ShowBase):

    # seconds between updates of the 3D map
    MAP_PERIOD = 1.0

    def __init__(self, createSimulation, options):

        ShowBase.__init__(self)

        self.createSimulation = createSimulation
        self.options = options
        self.speed = options["speed"]
        self.paused = False

        self.disableMouse()
        self.setBackgroundColor(0.02, 0.02, 0.03)
        self.render.setAntialias(AntialiasAttrib.MMultisample)

        # the cave fills the left side of the window
        self.camNode.getDisplayRegion(0).setDimensions(0, 0.56, 0, 1)

        # the rover's map is its own small world, seen by another camera
        self.mapRoot = NodePath("MapRoot")
        self.createMapCamera()

        # view angle of the map, changed by dragging the mouse
        self.mapTurn = -35.0
        self.mapTilt = 42.0
        self.mapDistance = 34.0
        self.lastMouse = None

        # the picture from the rover
        self.roverTexture = Texture()
        card = CardMaker("picture")
        card.setFrame(0, 1, 0, 1)

        picture = self.render2d.attachNewNode(card.generate())
        picture.setTexture(self.roverTexture)
        picture.setPos(0.13, 0, -1)
        picture.setScale(0.87, 1, 0.71)

        self.createLabels()

        self.accept("escape", self.userExit)
        self.accept("space", self.togglePause)
        self.accept("arrow_up", self.changeSpeed, [2])
        self.accept("arrow_down", self.changeSpeed, [0.5])
        self.accept("wheel_up", self.zoom, [0.88])
        self.accept("wheel_down", self.zoom, [1.14])
        self.accept("l", self.setSensor, ["lidar"])
        self.accept("v", self.setSensor, ["camera"])
        self.accept("c", self.changeCave)
        self.accept("r", self.startRun)

        self.simulation = None
        self.startRun()
        self.taskMgr.add(self.update, "update")

    def createMapCamera(self):

        self.mapCamera = self.makeCamera(
            self.win,
            scene=self.mapRoot,
            displayRegion=(0.565, 1, 0.36, 1)
        )
        self.mapCamera.reparentTo(self.mapRoot)
        self.mapCamera.node().getLens().setFov(48)

        region = self.mapCamera.node().getDisplayRegion(0)
        region.setClearColorActive(True)
        region.setClearColor((0.05, 0.055, 0.075, 1))
        region.setClearDepthActive(True)

    def createLabels(self):

        self.createLabel("CAVE (extra light added for viewing)", -0.98, 0.94)
        self.createLabel("ROVER'S OWN 3D MAP (ceiling hidden)", 0.15, 0.94)
        self.sensorLabel = self.createLabel("", 0.15, -0.35)
        self.status = self.createLabel("", -0.98, -0.72, size=0.036)

        for i, (text, color) in enumerate([
            ("safe ground", (*SAFE_COLOR, 1)),
            ("hazard", (*HAZARD_COLOR, 1)),
            ("walls", (0.6, 0.68, 0.85, 1)),
            ("estimated path", ESTIMATE_COLOR),
            ("true path", TRUE_COLOR),
            ("next goal", GOAL_COLOR)
        ]):
            self.createLabel(text, 0.15, 0.885 - 0.045 * i, color, 0.034)

    def createLabel(self, text, x, y, color=(1, 1, 1, 1), size=0.04):

        label = OnscreenText(
            text=text,
            fg=color,
            shadow=(0, 0, 0, 0.8),
            align=TextNode.ALeft,
            mayChange=True,
            parent=self.render2d
        )

        # the window is wider than it is tall
        label.setScale(size * 0.56, size)
        label.setPos(x, y)

        return label

    def togglePause(self):

        self.paused = not self.paused

    def changeSpeed(self, factor):

        self.speed = max(0.5, min(32, self.speed * factor))

    def zoom(self, factor):

        self.mapDistance = max(8, min(160, self.mapDistance * factor))

    def setSensor(self, sensor):

        self.options["sensor"] = sensor
        self.startRun()

    def changeCave(self):

        names = self.options["caves"]
        place = -1

        if self.options["cave"] in names:
            place = names.index(self.options["cave"])

        self.options["cave"] = names[(place + 1) % len(names)]
        self.startRun()

    # build a new simulation and everything drawn for it
    def startRun(self):

        if self.simulation is not None:

            if self.simulation.camera is not None:
                self.simulation.camera.close()

            self.simulation.world.cave.removeNode()
            self.scene.removeNode()
            self.mapNode.removeNode()

        self.simulation = self.createSimulation(self.options, self.win)
        self.waiting = 0.0
        self.lastScan = -1
        self.lastMap = -self.MAP_PERIOD
        self.eye = None

        cave = self.simulation.world.cave
        cave.reparentTo(self.render)
        cave.setShader(CAVE_SHADER, 1)

        self.scene = self.render.attachNewNode("Moving")
        self.roverModel = RoverModel(self.scene)
        self.pointNode = self.scene.attachNewNode("points")

        self.mapNode = self.mapRoot.attachNewNode("Map")
        self.boxNode = self.mapNode.attachNewNode("boxes")
        self.pathNode = self.mapNode.attachNewNode("paths")
        self.marker = createBox(
            self.mapNode,
            (2.4, 1.6, 0.9),
            ESTIMATE_COLOR[:3]
        )

        # the cave cannot be drawn before the lights have a position
        self.updateMainCamera(0.0)

    # run as many fixed steps as needed to keep up with real time
    def update(self, task):

        dt = min(self.clock.getDt(), 0.05)
        simulation = self.simulation
        step = simulation.settings.timeStep

        if not self.paused and not simulation.isDone():

            self.waiting += dt * self.speed
            steps = 0

            while self.waiting >= step and steps < 12:

                if simulation.isDone():
                    break

                simulation.step()
                self.waiting -= step
                steps += 1

            # do not try to catch up forever on a slow computer
            if steps == 12:
                self.waiting = 0.0

        self.draw(dt * max(1, self.speed))

        return task.cont

    def draw(self, dt, full=False):

        simulation = self.simulation

        self.roverModel.update(simulation.rover, dt)
        self.updateMainCamera(dt)
        self.updateMapCamera()

        if simulation.scanNumber != self.lastScan:

            self.lastScan = simulation.scanNumber
            self.drawScan()
            self.drawPaths()
            self.drawPicture()

        wait = self.MAP_PERIOD * max(1, self.speed / 4)

        if full or simulation.time - self.lastMap >= wait:

            self.lastMap = simulation.time
            self.drawMap()

        self.drawStatus()

    # follow the rover from behind without going through a wall
    def updateMainCamera(self, dt):

        simulation = self.simulation
        rover = simulation.rover
        rotation, position = rover.getTruePose()

        top = position + np.array([0, 0, 1.5])
        behind = getRotation(rover.yaw - 0.5) @ np.array([-0.93, 0, 0.36])
        free = simulation.world.castRays(top, behind[None], 8.0)[0]
        wanted = top + behind * min(free * 0.85, 7.0)

        if self.eye is None:
            self.eye = wanted

        self.eye = self.eye + (wanted - self.eye) * min(1, dt * 1.5)

        self.cam.setPos(*self.eye)
        self.cam.lookAt(*(top + rotation[:, 0] * 1.5 - [0, 0, 0.6]))
        self.camLens.setNear(0.1)
        self.camLens.setFov(68)
        self.camLens.setAspectRatio(
            self.win.getXSize() * 0.56 / self.win.getYSize()
        )

        cave = simulation.world.cave
        front = position + rotation @ np.array([1.0, 0, 1.1])
        side = rotation[:, 1] * 0.3
        aim = rotation[:, 0] - rotation[:, 2] * 0.2

        cave.setShaderInput("lampLeft", *(front + side))
        cave.setShaderInput("lampRight", *(front - side))
        cave.setShaderInput("aim", *(aim / np.linalg.norm(aim)))
        cave.setShaderInput("eye", *self.eye)
        cave.setShaderInput("brightness", simulation.settings.headlights)

    def updateMapCamera(self):

        # drag with the left mouse button to look around the map
        watcher = self.mouseWatcherNode

        if (
            watcher is not None and watcher.hasMouse()
            and watcher.isButtonDown("mouse1")
        ):
            x, y = watcher.getMouse()

            if self.lastMouse is not None:

                self.mapTurn -= (x - self.lastMouse[0]) * 120
                self.mapTilt -= (y - self.lastMouse[1]) * 70
                self.mapTilt = max(8, min(89, self.mapTilt))

            self.lastMouse = (x, y)

        else:
            self.lastMouse = None

        rotation, position = self.simulation.navigator.estimator.getPose()
        turn, tilt = math.radians(self.mapTurn), math.radians(self.mapTilt)

        self.mapCamera.setPos(*(position + self.mapDistance * np.array([
            math.sin(turn) * math.cos(tilt),
            -math.cos(turn) * math.cos(tilt),
            math.sin(tilt)
        ])))
        self.mapCamera.lookAt(*position)
        self.mapCamera.node().getLens().setAspectRatio(
            self.win.getXSize() * 0.435 / (self.win.getYSize() * 0.64)
        )

        self.marker.setPos(*(position + rotation[:, 2] * 0.8))
        self.marker.setH(
            math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        )

    # points of the newest scan on the true cave walls
    def drawScan(self):

        node = GeomNode("points")
        navigator = self.simulation.navigator

        if len(navigator.lastPoints):

            # move them from the estimated to the true rover position
            rotation, position = navigator.estimator.getPose()
            trueRotation, truePosition = self.simulation.rover.getTruePose()
            local = (navigator.lastPoints - position) @ rotation

            # low points are green and high points are purple
            height = np.clip(local[:, 2] / 5, 0, 1)[:, None]
            colors = (
                np.array([0.1, 0.9, 0.75]) * (1 - height) +
                np.array([0.7, 0.45, 1.0]) * height
            )

            node.addGeom(createColorGeom(
                local @ trueRotation.T + truePosition,
                colors
            ))

        self.pointNode.removeNode()
        self.pointNode = self.scene.attachNewNode(node)
        self.pointNode.setRenderModeThickness(3)

    def drawLine(self, points, color, thickness):

        if len(points) < 2:
            return

        line = LineSegs()
        line.setColor(*color)
        line.setThickness(thickness)
        line.moveTo(*points[0])

        for point in points[1:]:
            line.drawTo(*point)

        self.pathNode.attachNewNode(line.create())

    def drawPaths(self):

        self.pathNode.removeNode()
        self.pathNode = self.mapNode.attachNewNode("paths")

        simulation = self.simulation
        navigator = simulation.navigator
        position = navigator.estimator.getPose()[1]
        lift = np.array([0, 0, 0.45])

        for path, color in [
            (simulation.truePath, TRUE_COLOR),
            (simulation.estimatedPath, ESTIMATE_COLOR)
        ]:
            self.drawLine([point + lift for point in path], color, 3)

        if navigator.target is None:
            return

        # planned path on top of the ground the rover measured
        voxelMap = navigator.map
        height = position[2]
        points = [position + lift]

        for x, y, *_ in navigator.follower.waypoints:

            floor = voxelMap.floor[voxelMap.toCell(x, y)]
            height = height if np.isnan(floor) else float(floor)
            points.append(np.array([x, y, height]) + lift)

        self.drawLine(points, PLAN_COLOR, 2)

        x, y = voxelMap.toWorld(navigator.target.i, navigator.target.j)
        goal = createBox(self.pathNode, (0.5, 0.5, 2.2), GOAL_COLOR[:3])
        goal.setPos(x, y, height + 1.1)

    # real camera picture, or the lidar scan as a range picture
    def drawPicture(self):

        simulation = self.simulation
        sensor = simulation.navigator.sensor

        if sensor is simulation.camera:

            picture = sensor.picture[::-1]
            self.sensorLabel.setText("ROVER CAMERA (only its own headlights)")

        else:

            picture = self.createRangePicture(sensor)
            self.sensorLabel.setText("3D LIDAR SCAN, 360 DEGREES (bright = close)")

        rows, columns = picture.shape[:2]

        if (self.roverTexture.getXSize(), self.roverTexture.getYSize()) != (
            columns,
            rows
        ):
            self.roverTexture.setup2dTexture(
                columns,
                rows,
                Texture.TUnsignedByte,
                Texture.FRgb
            )

        self.roverTexture.setRamImage(
            np.ascontiguousarray(picture).tobytes()
        )

    # rows are the beams, columns go around the rover with forward in the middle
    def createRangePicture(self, sensor):

        settings = self.simulation.settings
        distance = sensor.lastDistances.reshape(settings.raysPerBeam, -1)

        near = np.zeros_like(distance)
        hit = np.isfinite(distance)
        near[hit] = (1 - distance[hit] / settings.maxRange) ** 2

        # positive angles are to the left
        near = near[::-1].T[np.argsort(sensor.beamAngles)]
        near = np.repeat(near, 4, axis=0)

        # pixels are stored as blue, green and red
        picture = np.dstack([
            near * 0.75 + 0.05,
            near * 0.95 + 0.03,
            near ** 2 * 0.5 + 0.02
        ])

        return (picture * 255).astype(np.uint8)

    # boxes of the voxel map, the ceiling is left out so we can look inside
    def drawMap(self):

        navigator = self.simulation.navigator
        voxelMap = navigator.map
        index = np.argwhere((voxelMap.logOdds > 0) & (voxelMap.hits > 0))

        if len(index) == 0 or navigator.ground is None:
            return

        i, j = index[:, 0], index[:, 1]
        middles = voxelMap.origin + (index + 0.5) * voxelMap.size
        height = middles[:, 2] - voxelMap.floor[i, j]
        ground = navigator.ground[i, j]
        rover = navigator.estimator.getPose()[1][2]

        # cells without a floor are walls, only their lower part is drawn
        above = middles[:, 2] - voxelMap.lowestHit[i, j]
        isFloor = (height < voxelMap.cellZ * 1.5) | (
            np.isnan(height) & (ground == SAFE) & (above < voxelMap.cellZ)
        )
        isWall = np.isnan(height) & (ground != SAFE) & (above < 2.2) & (
            middles[:, 2] - rover < 5
        )
        isObject = (ground == HAZARD) & (height < 2.2)

        shade = np.clip(0.7 + (middles[:, 2] - rover) * 0.08, 0.45, 1.25)
        colors = np.array(WALL_COLOR)[None] * shade[:, None]
        colors[isFloor & (ground == SAFE)] = SAFE_COLOR
        colors[(isFloor | isObject) & (ground == HAZARD)] = HAZARD_COLOR

        # alternating light makes single cells easier to see
        colors *= (1 - 0.1 * ((i + j) % 2))[:, None]

        keep = isFloor | isWall | isObject
        node = GeomNode("boxes")
        node.addGeom(createBoxes(middles[keep], voxelMap.size, colors[keep]))

        self.boxNode.removeNode()
        self.boxNode = self.mapNode.attachNewNode(node)

    def getState(self):

        navigator, rover = self.simulation.navigator, self.simulation.rover

        if rover.lost:
            return rover.lost

        if navigator.finished:
            return "finished"

        if navigator.stopped:
            return "stopped, no sensor"

        return "paused" if self.paused else "exploring"

    def drawStatus(self):

        simulation = self.simulation
        navigator, rover = simulation.navigator, simulation.rover
        error = simulation.trace[-1][2] if simulation.trace else 0.0
        event = navigator.events[-1][1] if navigator.events else "-"
        area = 0.0

        if navigator.ground is not None:
            area = (navigator.ground == SAFE).sum() * navigator.map.cell ** 2

        self.status.setText(
            f"{self.options['cave']}   sensor: {self.options['sensor']}   "
            f"{self.getState()}   speed x{self.speed:g}\n"
            f"time {simulation.time:.0f} s   "
            f"driven {rover.distanceDriven:.0f} m   "
            f"stance: {rover.stance.name}   "
            f"tilt {math.degrees(rover.pitch):.0f} / "
            f"{math.degrees(rover.roll):.0f} deg\n"
            f"safe ground mapped {area:.0f} m2   "
            f"position error {error:.2f} m   "
            f"collisions {rover.collisions}\n"
            f"last event: {event}\n"
            "space pause   up/down speed   l lidar   v camera   c cave   r restart\n"
            "drag and scroll to move the map"
        )
