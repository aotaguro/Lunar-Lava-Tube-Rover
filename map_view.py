from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import CardMaker, PNMImage, TextNode, Texture


class MapView:

    def __init__(self, parent, gridMap):

        self.gridMap = gridMap
        self.width = gridMap.width
        self.height = gridMap.height

        # create map panel
        self.panel = DirectFrame(
            parent=parent,
            frameColor=(0.08, 0.08, 0.08, 0.9),
            frameSize=(-0.78, 0.02, -0.83, 0.08),
            pos=(-0.04, 0, -0.08)
        )

        self.title = OnscreenText(
            parent=self.panel,
            text="LIDAR MAP",
            pos=(-0.38, 0.025),
            scale=0.055,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=False
        )

        self.status = OnscreenText(
            parent=self.panel,
            text="Unknown: 0  Free: 0  Walls: 0",
            pos=(-0.38, -0.79),
            scale=0.035,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=True
        )

        # create map texture
        self.image = PNMImage(
            self.width,
            self.height,
            4
        )

        self.texture = Texture("slamMapTexture")

        card = CardMaker("slamMapCard")
        card.setFrame(*self.getMapFrame(-0.38))

        self.mapCard = self.panel.attachNewNode(
            card.generate()
        )

        self.mapCard.setTexture(
            self.texture
        )

        self.lastDrawTime = -1

        # start with a fully unknown map
        self.image.fill(0.18, 0.18, 0.18)
        self.image.alphaFill(1)

        # cells covered by the path and markers in the last drawing
        self.markedCells = set()

    # keep the true shape of the map inside the square panel
    def getMapFrame(self, center):

        longest = max(self.width, self.height)
        halfWidth = 0.34 * self.width / longest
        halfHeight = 0.34 * self.height / longest

        return (
            center - halfWidth,
            center + halfWidth,
            -0.38 - halfHeight,
            -0.38 + halfHeight
        )

    # update the map picture
    # pose is where the rover thinks it is, not the true position
    def draw(self, taskTime, pose, path, target):

        drawTime = int(taskTime * 5)

        if drawTime == self.lastDrawTime:
            return

        self.lastDrawTime = drawTime

        # only redraw cells that changed, the map is too big to redraw fully
        for x, y in self.gridMap.changedCells | self.markedCells:
            self.drawCell(x, y)

        self.gridMap.changedCells.clear()
        self.markedCells = set()

        # draw current path
        for start, end in zip(path, path[1:]):

            for x, y in self.gridMap.getLine(*start, *end):
                self.drawMark(x, y, 0.15, 0.45, 1)

        # draw current target
        if target is not None:
            self.drawMarker(target.x, target.y, 1, 0.15, 0.1)

        # draw rover position
        roverX, roverY = self.gridMap.worldToGrid(pose[0], pose[1])
        self.drawMarker(roverX, roverY, 0.1, 1, 0.2)

        self.texture.load(
            self.image
        )

        free = len(self.gridMap.freeCells)
        walls = len(self.gridMap.logOdds) - free

        self.status.setText(
            "Unknown: " + str(self.width * self.height - free - walls) +
            "  Free: " + str(free) +
            "  Walls: " + str(walls)
        )

    # draw one map cell
    def drawCell(self, x, y):

        shade = {
            -1: 0.18,
            0: 0.82,
            1: 0.02
        }[self.gridMap.getGrid()[y][x]]

        self.image.setXel(x, self.height - 1 - y, shade, shade, shade)

    # color one cell and remember to erase it next time
    def drawMark(self, x, y, red, green, blue):

        if self.gridMap.isInside(x, y):

            self.image.setXel(
                x,
                self.height - 1 - y,
                red,
                green,
                blue
            )
            self.markedCells.add((x, y))

    # draw a larger map marker
    def drawMarker(self, centerX, centerY, red, green, blue):

        for offsetY in range(-1, 2):

            for offsetX in range(-1, 2):

                self.drawMark(
                    centerX + offsetX,
                    centerY + offsetY,
                    red,
                    green,
                    blue
                )
