from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import CardMaker, PNMImage, TextNode, Texture

from map_view import MapView


# same drawing as the lidar map, only the panel is in the other corner
class VisualMapView(MapView):

    def __init__(self, parent, gridMap):

        self.gridMap = gridMap
        self.width = gridMap.width
        self.height = gridMap.height

        # create visual map panel
        self.panel = DirectFrame(
            parent=parent,
            frameColor=(0.08, 0.08, 0.08, 0.9),
            frameSize=(-0.02, 0.78, -0.83, 0.08),
            pos=(0.04, 0, -0.08)
        )

        self.title = OnscreenText(
            parent=self.panel,
            text="FORWARD SENSOR MAP",
            pos=(0.38, 0.025),
            scale=0.055,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=False
        )

        self.status = OnscreenText(
            parent=self.panel,
            text="Unknown: 0  Free: 0  Walls: 0",
            pos=(0.38, -0.79),
            scale=0.035,
            align=TextNode.ACenter,
            fg=(1, 1, 1, 1),
            mayChange=True
        )

        self.image = PNMImage(
            self.width,
            self.height,
            4
        )

        self.texture = Texture("visualMapTexture")

        card = CardMaker("visualMapCard")
        card.setFrame(*self.getMapFrame(0.38))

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
