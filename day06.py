import polars as pl

line = pl.col("line")
a = pl.col("a")
b = pl.col("b")
n = pl.col("n")

# Parse the input into a->b connections
lights = (
    pl.read_lines("input/day06.txt")
    .select(line.str.split("-"))
    .select(
        a=line.list.get(0).cast(pl.Int64),
        b=line.list.get(1).str.split(",").cast(pl.List(pl.Int64)),
    )
    .explode("b")
)

# Add connections in the opposite direction
lights = pl.concat([lights, lights.select(a=b, b=a)]).unique()

# Flatten it back to a->[b1, b2, ...]
lights = (
    lights.sort(a, b)
    .group_by(a, maintain_order=True)
    .agg(b)
    .with_columns(n=b.list.len())
)

# Each row now represents a single light `a`, with a list `b` of all lights it's
# connected to, and the count of those graph edges in `n`.  We know this
# describes a square, so the edge counts identify lights at corners, along the
# sides, and in the interior.

corners = lights.filter(n == 2)
sides = lights.filter(n == 3)
interior = lights.filter(n == 4)
exterior = pl.concat([corners, sides])

assert len(corners) == 4
assert len(corners) + len(sides) + len(interior) == len(lights)

# Traversing from corners along sides is easy enough, but traversing the
# interior is challenging as we don't know which direction an edge goes.
# Instead of hunting for the center, we'll label every light with an (x,y) grid
# coordinate.  Then finding the center will just be a coordinate lookup, and the
# labels might be useful for part 2.
#
# We'll do this in two passes; first to label the X axis, then the Y axis.  Take
# the first corner as (0,0), and its first connection as (1,0).  Follow side edges
# to label the entire X axis.  Then follow unlabeled connections to fill out each
# row along the Y axis.

Coord = pl.Struct({"x": pl.Int64, "y": pl.Int64})

ix = pl.col("ix")
prev = pl.col("prev")
coord = pl.col("coord")
coord_x = coord.struct.field("x")
coord_y = coord.struct.field("y")

labels: list[pl.DataFrame] = []

# First pass along X, starting with the first edge of the first corner.
df = corners.head(1).with_columns(
    prev=pl.lit(None).cast(pl.Int64),
    b=b.list.head(1),
    ix=0,
)

while True:
    # Label the current coordinate.
    labels.append(df.select(a, coord=pl.struct(x=ix, y=0).cast(Coord)))

    # Terminate at the opposite corner.
    if len(labels) > 1 and not df.filter(n == 2).is_empty():
        break

    # Otherwise follow the exterior edge.
    df = (
        df.explode("b")
        .filter(b.ne_missing(prev))
        .select(prev=a, a=b, ix=ix + 1)
        .join(exterior, on=a)
    )

# Second pass along Y, starting with the first row.
first_row = pl.concat(labels)
rows = [first_row.clear(), first_row]

while True:
    previous_row = rows[-2]
    current_row = rows[-1].join(lights, on=a)

    # Terminate at the bottom row.
    if len(rows) > 3 and not current_row.filter(n == 2).is_empty():
        break

    # Otherwise follow the unlabeled edge.
    rows.append(
        current_row.explode("b")
        .join(previous_row, left_on=b, right_on=a, how="anti")
        .join(current_row, left_on=b, right_on=a, how="anti")
        .select(a=b, coord=pl.struct(x=coord_x, y=coord_y + 1))
    )

grid = pl.concat(rows)

center = len(exterior) // 8
ans1 = grid.filter(coord_x == center, coord_y == center).select(a).item()

print("Answer 1:", ans1)

want_coord = pl.col("want_coord")
want_coord_x = want_coord.struct.field("x")
want_coord_y = want_coord.struct.field("y")

swap = pl.col("swap")
sign_x = pl.col("sign_x")
sign_y = pl.col("sign_y")
offset = pl.col("offset")
offset_x = offset.struct.field("x")
offset_y = offset.struct.field("y")

# We need to find the orientation where a few lights have specific coordinates.
# This can be brute-forced by testing all 8 orientations of the grid; every
# combination of swapping and flipping the axes.  We can then calculate the
# offset to the desired coordinates - the correct solution will have the same
# offset for all of them.

want_coords = pl.DataFrame(
    schema={
        "a": pl.Int64,
        "want_coord": Coord,
    },
    data={
        "a": [1, 2, 3],
        "want_coord": [
            {"x": 47, "y": 30},
            {"x": 29, "y": 59},
            {"x": 56, "y": 35},
        ],
    },
)

transforms = (
    pl.DataFrame({"swap": [True, False]})
    .join(pl.DataFrame({"sign_x": [1, -1]}), how="cross")
    .join(pl.DataFrame({"sign_y": [1, -1]}), how="cross")
)

transform_x = sign_x * pl.when(swap).then(coord_y).otherwise(coord_x)
transform_y = sign_y * pl.when(swap).then(coord_x).otherwise(coord_y)

solution = (
    grid.join(want_coords, on=a)
    .join(transforms, how="cross")
    .with_columns(
        offset=pl.struct(
            x=want_coord_x - transform_x,
            y=want_coord_y - transform_y,
        )
    )
    .group_by(swap, sign_x, sign_y, offset)
    .len()
    .filter(pl.col("len") == len(want_coords))
)

assert len(solution) == 1

# Now apply the solution transform and offset to find the answer.

ans2 = (
    grid.filter(a == 2026)
    .join(solution, how="cross")
    .select(
        coord=pl.struct(
            x=transform_x + offset_x,
            y=transform_y + offset_y,
        )
    )
    .item()
)

print("Answer 2:", f"{ans2['x']},{ans2['y']}")
