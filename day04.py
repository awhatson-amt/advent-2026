import polars as pl


def count_instructions(barcode: str):
    count = 1
    while count <= len(barcode):
        instructions = list(barcode[:count])
        match = True
        for i in range(count, len(barcode)):
            n = i % count
            c1 = instructions[n]
            c2 = barcode[i]
            if c2 == "?":
                continue
            if c1 == "?":
                instructions[n] = c2
                continue
            if c1 != c2:
                match = False
                break
        if match:
            return count
        count += 1
    raise RuntimeError(f"No match found, count={count}")


line = pl.col("line")

input = pl.read_lines("input/day04.txt")

ans1 = input.select(
    line.map_elements(count_instructions, return_dtype=pl.Int64).sum()
).item()

print("Answer 1:", ans1)

ans2 = count_instructions(input.select(line.str.join("")).item())

print("Answer 2:", ans2)
