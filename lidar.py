from range_sensor import RangeSensor


# omnidirectional range sensor, the ray settings come from settings.py
class LidarSensor(RangeSensor):

    def __init__(self, rover, world, settings, random):

        super().__init__(
            rover,
            world,
            settings.numRays,
            settings.fieldOfView,
            settings.maxDistance,
            settings.rangeNoise,
            settings.dropoutChance,
            random
        )
