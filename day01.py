import polars as pl

counts = (
    pl.read_lines("input/day01.txt", name="id")
    .select(pl.col("id").cast(pl.Int64))
    .group_by("id")
    .len()
)

top3 = counts.top_k(3, by="len")
print("Answer 1:", top3["id"].product())

bot3 = counts.bottom_k(3, by="len")
print("Answer 2:", bot3["id"].product())
