import polars as pl

initial = "r"
waypoints = list("oygbvr")

next = pl.col("next")
next_n = pl.col("next_n")
prev_n = pl.col("prev_n")

program = pl.read_lines("input/day02.txt").select(
    next=pl.first().str.split("").explode()
)

df1 = (
    program.with_columns(
        next_n=next.replace_strict(waypoints, range(len(waypoints))),
    )
    .with_columns(
        prev_n=next_n.shift(1, fill_value=waypoints.index(initial)),
    )
    .with_columns(
        distance=((next_n - prev_n - 1) % len(waypoints) + 1),
    )
)

print("Answer 1:", df1["distance"].sum())

df2 = (
    program.group_by(next)
    .len("count")
    .with_columns(
        next_n=next.replace_strict(waypoints, range(len(waypoints))),
    )
    .sort(next_n, descending=True)
    .with_columns(
        prev_n=next_n.shift(1, fill_value=waypoints.index(initial)),
    )
    .with_columns(
        distance=((next_n - prev_n - 1) % len(waypoints) + 1),
    )
)

ans2 = df2.select(
    (pl.col("count") - 1).sum() * len(waypoints)  # distance from loops
    + pl.col("distance").sum()  # distance between loops
).item()

print("Answer 2:", ans2)
