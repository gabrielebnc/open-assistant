"""Where the panels are: on a grid of square cells, and never one over another."""

from collections.abc import Iterator, Mapping
from typing import NamedTuple

# These keep the cells square and nearly fill the screen of a 14-inch MacBook Pro.
COLUMNS = 10
ROWS = 6


class Area(NamedTuple):
    """Part of the grid. The edges are counted in cells, `right` and `bottom` are outside."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def overlaps(self, other: "Area") -> bool:
        return (
            self.left < other.right
            and other.left < self.right
            and self.top < other.bottom
            and other.top < self.bottom
        )

    def fits(self, smallest: tuple[int, int]) -> bool:
        """Whether it is on the grid and not smaller than `smallest` (width and height)."""
        return (
            self.left >= 0
            and self.top >= 0
            and self.right <= COLUMNS
            and self.bottom <= ROWS
            and self.width >= smallest[0]
            and self.height >= smallest[1]
        )

    def distance(self, other: "Area") -> int:
        return abs(self.left - other.left) + abs(self.top - other.top)


Areas = Mapping[str, Area]
Sizes = Mapping[str, tuple[int, int]]  # the smallest width and height of each panel


def move(
    areas: Areas, smallest: Sizes, name: str, left: int, top: int, pointer: tuple[int, int]
) -> Areas:
    """Move a panel to a corner. Over another panel, the two change places and sizes.

    `pointer` is the cell under the mouse pointer. Nothing changes when there is no room.
    """
    old = areas[name]
    left = min(max(left, 0), COLUMNS - old.width)
    top = min(max(top, 0), ROWS - old.height)
    wanted = Area(left, top, left + old.width, top + old.height)
    others = {other: area for other, area in areas.items() if other != name}
    if _is_free(wanted, others):
        return {**areas, name: wanted}
    under = Area(*pointer, pointer[0] + 1, pointer[1] + 1)
    for other, area in others.items():
        if area.overlaps(under):
            if area.fits(smallest[name]) and old.fits(smallest[other]):
                return {**areas, name: area, other: old}
            return areas
    near = [
        spot
        for spot in _spots(old.width, old.height)
        if spot.overlaps(under) and _is_free(spot, others)
    ]
    return {**areas, name: min(near, key=wanted.distance)} if near else areas


def resize(areas: Areas, smallest: Sizes, name: str, wanted: Area) -> Areas:
    """Bring the edges of a panel as near to `wanted` as possible. Panels in the way get smaller."""
    result, area = areas, areas[name]
    moved = True
    while moved:
        moved = False
        for edge in Area._fields:
            now, end = getattr(area, edge), getattr(wanted, edge)
            if now == end:
                continue
            step = area._replace(**{edge: now + (1 if end > now else -1)})
            others = _make_way(areas, smallest, name, step) if step.fits(smallest[name]) else None
            if others is not None:
                result, area, moved = {**others, name: step}, step, True
    return result


def place(areas: Areas, smallest: Sizes, name: str, wanted: Area) -> Areas:
    """Add a panel at `wanted`, else in the free space, else in half of the largest panel.

    Without any room, the panel is not in the result.
    """
    if wanted.fits(smallest[name]) and _is_free(wanted, areas):
        return {**areas, name: wanted}
    width, height = smallest[name]
    free = [
        spot
        for w in range(width, min(max(width, wanted.width), COLUMNS) + 1)
        for h in range(height, min(max(height, wanted.height), ROWS) + 1)
        for spot in _spots(w, h)
        if _is_free(spot, areas)
    ]
    if free:
        best = max(free, key=lambda spot: (spot.width * spot.height, -spot.distance(wanted)))
        return {**areas, name: best}
    for other, area in sorted(
        areas.items(), key=lambda item: item[1].width * item[1].height, reverse=True
    ):
        column, row = (area.left + area.right) // 2, (area.top + area.bottom) // 2
        for kept, given in (
            (area._replace(bottom=row), area._replace(top=row)),
            (area._replace(right=column), area._replace(left=column)),
        ):
            if kept.fits(smallest[other]) and given.fits(smallest[name]):
                return {**areas, other: kept, name: given}
    return areas


def _is_free(area: Area, areas: Areas) -> bool:
    return not any(area.overlaps(other) for other in areas.values())


def _spots(width: int, height: int) -> Iterator[Area]:
    for top in range(ROWS - height + 1):
        for left in range(COLUMNS - width + 1):
            yield Area(left, top, left + width, top + height)


def _make_way(areas: Areas, smallest: Sizes, name: str, grown: Area) -> Areas | None:
    """The other panels, cut where `grown` covers them. None if one would be too small."""
    old = areas[name]
    result = {}
    for other, area in areas.items():
        if other == name:
            continue
        if area.overlaps(grown):
            cuts = []
            if area.left >= old.right:
                cuts.append(area._replace(left=grown.right))
            if area.right <= old.left:
                cuts.append(area._replace(right=grown.left))
            if area.top >= old.bottom:
                cuts.append(area._replace(top=grown.bottom))
            if area.bottom <= old.top:
                cuts.append(area._replace(bottom=grown.top))
            cuts = [cut for cut in cuts if cut.fits(smallest[other])]
            if not cuts:
                return None
            area = max(cuts, key=lambda cut: cut.width * cut.height)
        result[other] = area
    return result
