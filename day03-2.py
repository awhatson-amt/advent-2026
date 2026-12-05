import polars as pl

tree = "#"

x = pl.col("x")
y = pl.col("y")
value = pl.col("value")
id = pl.col("id")
dx = pl.col("dx")
dy = pl.col("dy")
id2, id3, id4 = (pl.col(f"id{n}") for n in (2, 3, 4))
x2, x3, x4 = (pl.col(f"x{n}") for n in (2, 3, 4))
y2, y3, y4 = (pl.col(f"y{n}") for n in (2, 3, 4))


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

# Create a sparse dataframe with a row per tree, and an id column.
trees = grid.filter(value == tree).with_row_index("id").select(id, x, y)

edges = (
    # Calculate dx/dy edges between each pair of trees as potential top-left and
    # top-right corners of a square.
    trees.join_where(trees, id < id2, suffix="2")
    .with_columns(dx=x2 - x, dy=y2 - y)
    # Calculate the bottom-right coordinate, and filter out non-trees.
    #  (dx,dy) rotated 90 degrees is (-dy,dx)
    .with_columns(x3=x2 - dy, y3=y2 + dx)
    .join(trees, left_on=[x3, y3], right_on=[x, y], suffix="3")
    # Calculate the bottom-left coordinate, and filter out non-trees.
    #  (dx,dy) rotated 180 degrees is (-dx,-dy)
    .with_columns(x4=x3 - dx, y4=y3 - dy)
    .join(trees, left_on=[x4, y4], right_on=[x, y], suffix="4")
    # Use sorted ids to uniquely identify each square.
    .unique(pl.concat_arr(id, id2, id3, id4).arr.sort())
)

ans2 = len(edges)
print("Answer 2:", ans2)
