import polars as pl

initial = "r"
waypoints = list("roygbv")

df = (
    pl.read_lines("input/day02.txt")
    .select(pl.first().str.split("").explode())
    .select(
        pos=pl.first().shift(1, fill_value=initial),
        next=pl.first(),
    )
    .with_columns(
        pos_n=pl.col("pos").replace_strict(waypoints, range(len(waypoints))),
        next_n=pl.col("next").replace_strict(waypoints, range(len(waypoints))),
    )
    .with_columns(
        distance=((pl.col("next_n") - pl.col("pos_n") - 1) % len(waypoints) + 1),
    )
)

print("Answer 1:", df["distance"].sum())
