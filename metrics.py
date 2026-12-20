# share that does not crash when nothing was mapped
def divide(a, b):

    return a / b if b else 0.0


# cells that have a match in the other map within one cell
def countNear(cells, others):

    return sum(
        1 for x, y in cells
        if any(
            (x + offsetX, y + offsetY) in others
            for offsetX in (-1, 0, 1)
            for offsetY in (-1, 0, 1)
        )
    )


# compare a finished map with the true cave, both use the same grid
def scoreMap(gridMap, truth):

    mapped = {
        cell for cell, value in gridMap.logOdds.items()
        if value > 0
    }

    correct = len(mapped & truth.walls)

    return {
        "percent_mapped": 100 * divide(
            len(gridMap.freeCells & truth.reachable),
            len(truth.reachable)
        ),
        "precision": divide(correct, len(mapped)),
        "recall": divide(correct, len(truth.walls)),
        "iou": divide(correct, len(mapped | truth.walls)),

        # the same scores when being one cell off still counts
        "precision_1cell": divide(
            countNear(mapped, truth.walls),
            len(mapped)
        ),
        "recall_1cell": divide(
            countNear(truth.walls, mapped),
            len(truth.walls)
        ),

        # cells called free that are not inside the cave
        "false_free_percent": 100 * divide(
            len(gridMap.freeCells - truth.free),
            len(gridMap.freeCells)
        )
    }
