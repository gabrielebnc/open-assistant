import itertools
import random

from openassistant.window.grid import COLUMNS, ROWS, Area, Areas, Sizes, move, place, resize

START = {
    "clock": Area(0, 0, 4, 2),
    "timers": Area(0, 2, 4, 4),
    "talk": Area(0, 4, 4, 6),
    "shopping": Area(4, 0, 7, 6),
    "todo": Area(7, 0, 10, 6),
}
SMALLEST = {"clock": (2, 1), "timers": (2, 1), "talk": (2, 2), "shopping": (2, 2), "todo": (2, 2)}


def without(*names: str) -> dict[str, Area]:
    return {name: area for name, area in START.items() if name not in names}


def check(areas: Areas, smallest: Sizes) -> None:
    for name, area in areas.items():
        assert area.fits(smallest[name]), (name, area)
    for one, other in itertools.combinations(areas.values(), 2):
        assert not one.overlaps(other), (one, other)


def test_resize_makes_the_neighbour_smaller() -> None:
    result = resize(START, SMALLEST, "clock", Area(0, 0, 9, 2))

    assert result == {**START, "clock": Area(0, 0, 5, 2), "shopping": Area(5, 0, 7, 6)}


def test_resize_stops_at_the_smallest_neighbour() -> None:
    result = resize(START, SMALLEST, "clock", Area(0, 0, 4, 6))

    assert result == {**START, "clock": Area(0, 0, 4, 3), "timers": Area(0, 3, 4, 4)}


def test_resize_stops_at_its_own_smallest_size() -> None:
    result = resize(START, SMALLEST, "clock", Area(0, 0, 1, 1))

    assert result == {**START, "clock": Area(0, 0, 2, 1)}


def test_resize_stops_at_the_border() -> None:
    areas = {"clock": Area(4, 2, 6, 4)}

    result = resize(areas, SMALLEST, "clock", Area(-5, -5, 50, 50))

    assert result == {"clock": Area(0, 0, COLUMNS, ROWS)}


def test_move_to_free_cells() -> None:
    areas = without("todo")

    result = move(areas, SMALLEST, "shopping", 7, 0, (8, 0))

    assert result == {**areas, "shopping": Area(7, 0, 10, 6)}


def test_move_over_a_panel_changes_places() -> None:
    result = move(START, SMALLEST, "shopping", 7, 0, (8, 0))

    assert result == {**START, "shopping": Area(7, 0, 10, 6), "todo": Area(4, 0, 7, 6)}


def test_move_over_a_panel_changes_sizes() -> None:
    result = move(START, SMALLEST, "clock", 4, 0, (5, 1))

    assert result == {**START, "clock": Area(4, 0, 7, 6), "shopping": Area(0, 0, 4, 2)}


def test_move_stops_at_the_border() -> None:
    areas = {"clock": Area(0, 0, 4, 2)}

    far = move(areas, SMALLEST, "clock", 30, 30, (30, 30))
    near = move(far, SMALLEST, "clock", -30, -30, (-30, -30))

    assert far == {"clock": Area(6, 4, 10, 6)}
    assert near == areas


def test_move_does_not_change_places_when_too_small() -> None:
    areas = {"clock": Area(0, 0, 2, 1), "talk": Area(2, 0, 4, 2)}

    assert move(areas, SMALLEST, "clock", 2, 0, (2, 0)) == areas
    assert move(areas, SMALLEST, "talk", 0, 0, (0, 0)) == areas


def test_move_lands_on_the_nearest_free_area_under_the_pointer() -> None:
    areas = {"clock": Area(0, 4, 4, 6), "talk": Area(4, 0, 6, 2)}

    result = move(areas, SMALLEST, "clock", 3, 0, (6, 0))

    assert result == {**areas, "clock": Area(6, 0, 10, 2)}


def test_move_without_a_free_area_changes_nothing() -> None:
    areas = without("todo")

    # The free cells are 3 wide, the clock is 4.
    assert move(areas, SMALLEST, "clock", 6, 0, (7, 0)) == areas


def test_place_where_wanted() -> None:
    areas = without("todo")

    result = place(areas, SMALLEST, "todo", Area(7, 0, 9, 4))

    assert result == {**areas, "todo": Area(7, 0, 9, 4)}


def test_place_in_the_largest_free_space() -> None:
    areas = without("todo")

    result = place(areas, SMALLEST, "todo", START["clock"])

    assert result == {**areas, "todo": Area(7, 0, 10, 2)}


def test_place_in_half_of_the_largest_panel() -> None:
    areas = {"shopping": Area(0, 0, 4, 6), "talk": Area(4, 0, 10, 6)}

    result = place(areas, SMALLEST, "todo", Area(0, 0, 3, 6))

    assert result == {
        "shopping": areas["shopping"],
        "talk": Area(4, 0, 10, 3),
        "todo": Area(4, 3, 10, 6),
    }


def test_place_without_room() -> None:
    areas = {
        f"panel{column}{row}": Area(column, row, column + 2, row + 2)
        for column in range(0, COLUMNS, 2)
        for row in range(0, ROWS, 2)
    }
    smallest = {name: (2, 2) for name in [*areas, "new"]}
    assert len(areas) == 15

    result = place(areas, smallest, "new", Area(0, 0, 2, 2))

    assert result == areas


def test_place_of_a_huge_area() -> None:
    result = place({}, SMALLEST, "todo", Area(0, 0, 10**9, 10**9))

    assert result == {"todo": Area(0, 0, COLUMNS, ROWS)}


def test_random_operations_never_break_the_grid() -> None:
    smallest = {**SMALLEST, "weather": (2, 1), "news": (2, 2)}
    names = list(smallest)
    chance = random.Random(1)

    def spot() -> Area:
        left, top = chance.randint(-3, 12), chance.randint(-3, 8)
        return Area(left, top, left + chance.randint(-1, 12), top + chance.randint(-1, 8))

    for _ in range(300):
        areas: Areas = START
        for _ in range(40):
            name = chance.choice(names)
            if name not in areas:
                areas = place(areas, smallest, name, spot())
            elif (operation := chance.choice(("move", "resize", "close"))) == "close":
                areas = {other: area for other, area in areas.items() if other != name}
            else:
                before = set(areas)
                if operation == "move":
                    pointer = (chance.randint(-3, 12), chance.randint(-3, 8))
                    corner = spot()
                    areas = move(areas, smallest, name, corner.left, corner.top, pointer)
                else:
                    areas = resize(areas, smallest, name, spot())
                assert set(areas) == before
            check(areas, smallest)
