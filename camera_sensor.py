from range_sensor import RangeSensor
from settings import FORWARD_SENSOR


# forward facing idealized range sensor
# no image is rendered, so this does not test visual SLAM or working in the dark
class CameraSensor(RangeSensor):

    def __init__(self, rover, world, settings, random):

        super().__init__(
            rover,
            world,
            FORWARD_SENSOR["numRays"],
            FORWARD_SENSOR["fieldOfView"],
            FORWARD_SENSOR["maxDistance"],
            settings.rangeNoise,
            settings.dropoutChance,
            random
        )
