import math


# wheel encoder and IMU readings with errors
class Odometry:

    def __init__(self, settings, random):

        self.random = random
        self.settings = settings

        # these errors stay the same for a whole run, so they build up over time
        self.scale = 1 + random.gauss(0, settings.encoderScaleError)
        self.bias = math.radians(random.gauss(0, settings.gyroBias))

    # how far the rover really moves when the wheels turn this far
    def applySlip(self, wheelDistance, slipEventActive):

        if slipEventActive:
            slip = self.settings.slipEventAmount
        else:
            slip = self.random.gauss(
                self.settings.slipMean,
                self.settings.slipNoise
            )

        return wheelDistance * (1 - slip)

    # encoders measure the wheels and the gyro measures the real turn
    def read(self, wheelDistance, trueTurn, dt):

        distance = wheelDistance * self.scale

        # random error grows with the square root of distance and time,
        # so it does not depend on the size of the time step
        distance += self.random.gauss(
            0,
            self.settings.encoderNoise * math.sqrt(abs(wheelDistance))
        )

        turn = trueTurn + self.bias * dt + self.random.gauss(
            0,
            math.radians(self.settings.gyroNoise) * math.sqrt(dt)
        )

        return distance, turn
