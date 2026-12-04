from functools import reduce

import polars as pl

tree = "#"

x = pl.col("x")
y = pl.col("y")
value = pl.col("value")

d = pl.col("d")
i = pl.col("i")
x_neighbours = pl.col("x_neighbours")
y_neighbours = pl.col("y_neighbours")
d_neighbours = pl.col("d_neighbours")
squares = pl.col("squares")


def neighbour_offsets(axis: pl.Expr, pos: pl.Expr) -> pl.Expr:
    # Collect the positions of all neighbours along the axis.
    # eg. a point (x,y) might have x-axis neighbours at {y-a, y, y+n, y+m}.
    neighbours = pos.over(axis, mapping_strategy="join")
    # Convert these to relative offsets, keeping only positive offsets.
    # eg. that point (x,y) will have offsets {n, m}.
    offsets = (neighbours - pos).list.filter(pl.element() > 0)
    return offsets


def set_intersection(*sets: pl.Expr) -> pl.Expr:
    return reduce(lambda a, b: a.list.set_intersection(b), sets)


# Parse the input into row-per-coordinate form.
grid = (
    pl.read_lines("input/day03.txt")
    .select(value=pl.first().str.split(""))
    .with_columns(
        x=pl.int_ranges(value.list.len()),
        y=pl.int_range(pl.len()),
    )
    .explode("x", "value")
)

df1 = (
    # Create a sparse dataset with a row per tree.
    grid.filter(value == tree)
    .select(x, y)
    # Add diagonal coordinates.  Positions with the same d are on the same
    # top-left to bottom-right diagonal; i is their index on that diagonal.
    .with_columns(
        d=x - y,
        i=pl.min_horizontal(x, y),
    )
    # Collect the relative offset of each neighbour along the x/y/d axes.
    # This gives each point a list of offsets to neighbours that come after it
    # along that axis.
    .with_columns(
        x_neighbours=neighbour_offsets(x, y),
        y_neighbours=neighbour_offsets(y, x),
        d_neighbours=neighbour_offsets(d, i),
    )
    # We find squares where we have neighbours at the same offset along each
    # axis, which can be found easily as the set intersection of the neighbour
    # offsets.  This effectively gives each point a list of the side-lengths of
    # squares whose top-left corner is at that point.
    .with_columns(
        squares=set_intersection(x_neighbours, y_neighbours, d_neighbours),
    )
)

ans1 = df1.select(squares.list.len().sum()).item()
print("Answer 1:", ans1)
