from frontier_planner import FrontierPlanner


class VisualFrontierPlanner(FrontierPlanner):

    # forward facing mapping works best when it moves toward the edge of visible space
    def getScore(self, frontier, gridMap):

        return (
            frontier.distance * 0.2
            - self.getStartDistance(frontier, gridMap) * 1.0
            - frontier.size * gridMap.cellSize * 0.5
        )
