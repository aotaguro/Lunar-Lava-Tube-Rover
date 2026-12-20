import math


#stores a single wall point
class PointCloudPoint:

    def __init__(self, x, y, z):

        self.x = x
        self.y = y
        self.z = z


#converts range readings into map points
class PointCloud:

    def __init__(self):

        #stores all detected points
        self.points = []


    #place every reading using the pose the rover thinks it has
    def createPointCloud(self, scan, pose):

        #remove previous scan
        self.points.clear()

        x, y, heading = pose

        #go through every beam
        for reading in scan:

            #ignore beams that returned nothing
            if not reading.hit:
                continue

            #the scan is flat, so the height is always 0
            self.points.append(

                PointCloudPoint(

                    x + math.cos(heading + reading.angle) * reading.distance,
                    y + math.sin(heading + reading.angle) * reading.distance,
                    0

                )

            )

        return self.points
