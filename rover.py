import math


# true state of the rover, the navigation code must never read this
class Rover:

    def __init__(self, render, loader, settings, x=0, y=0, heading=math.pi / 2):

        # the node sits at the center of the body
        self.model = render.attachNewNode("Rover")

        # the box model has its origin in a corner, so shift it to the center
        if loader is not None:

            box = loader.loadModel("models/box")
            box.reparentTo(self.model)
            box.setScale(settings.bodyWidth, settings.bodyLength, 0.8)
            box.setPos(-settings.bodyWidth / 2, -settings.bodyLength / 2, 0)

        self.width = settings.bodyWidth
        self.length = settings.bodyLength
        self.distanceDriven = 0.0

        self.setTruePose(x, y, heading)

    # heading is in radians, 0 points toward positive X
    def setTruePose(self, x, y, heading):

        self.x = x
        self.y = y
        self.heading = heading

        # Panda3D heading 0 points toward positive Y
        self.model.setPos(x, y, -2)
        self.model.setH(math.degrees(heading) - 90)

    def getTruePose(self):

        return self.x, self.y, self.heading

    # kinematic move, returns False if the cave wall stopped the rover
    def move(self, distance, turn, world):

        heading = self.heading + turn
        x = self.x + math.cos(self.heading + turn / 2) * distance
        y = self.y + math.sin(self.heading + turn / 2) * distance

        if world.isBodyTouchingWall(
            x,
            y,
            heading,
            self.width,
            self.length
        ):
            return False

        self.distanceDriven += abs(distance)
        self.setTruePose(x, y, heading)

        return True

    def getModel(self):

        return self.model
