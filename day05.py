import re
from enum import StrEnum
from typing import TypedDict

import polars as pl


class Op(StrEnum):
    APPEND = "+="
    MULTIPLY = "*"
    DIVIDE = "/"
    REPLACE = "->"
    OCTAL = "oct"
    BACKSPACE = "bksp"


class ParsedOp(TypedDict):
    op: Op | None
    arg1: int | None
    arg2: int | None


Button = pl.Struct(
    {
        "op": pl.Enum(Op),
        "arg1": pl.Int64,
        "arg2": pl.Int64,
    }
)


def parse_button(button: str) -> ParsedOp:
    if match := re.match(r"\[([0-9])\]", button):
        return ParsedOp(op=Op.APPEND, arg1=int(match[1]), arg2=None)
    if match := re.match(r"\[\*([0-9])\]", button):
        return ParsedOp(op=Op.MULTIPLY, arg1=int(match[1]), arg2=None)
    if match := re.match(r"\[/([0-9])\]", button):
        return ParsedOp(op=Op.DIVIDE, arg1=int(match[1]), arg2=None)
    if match := re.match(r"\[([0-9])->([0-9])\]", button):
        return ParsedOp(op=Op.REPLACE, arg1=int(match[1]), arg2=int(match[2]))
    if button == "[oct]":
        return ParsedOp(op=Op.OCTAL, arg1=None, arg2=None)
    if button == "[bksp]":
        return ParsedOp(op=Op.BACKSPACE, arg1=None, arg2=None)
    raise RuntimeError(f"Unsupported button: {button}")


def compile_button(input: pl.Expr, op: Op | None, arg1: pl.Expr, arg2: pl.Expr):
    if op is None:
        return input
    match op:
        case Op.APPEND:
            return input * 10 + arg1
        case Op.MULTIPLY:
            return input * arg1
        case Op.DIVIDE:
            return input // arg1
        case Op.REPLACE:
            return (
                input.cast(pl.String)
                .str.replace_all(arg1.cast(pl.String), arg2.cast(pl.String))
                .cast(pl.Int64)
            )
        case Op.OCTAL:
            return pl.format("{:o}", input).cast(pl.Int64)
        case Op.BACKSPACE:
            return input // 10


def apply_button(input: pl.Expr, button: pl.Expr):
    op = button.struct.field("op")
    arg1 = button.struct.field("arg1")
    arg2 = button.struct.field("arg2")

    result = input
    for known_op in reversed(list(Op)):
        result = (
            pl.when(op == known_op)
            .then(compile_button(input, known_op, arg1, arg2))
            .otherwise(result)
        )

    return result


button = pl.col("button")
button2 = pl.col("button2")
button3 = pl.col("button3")
result = pl.col("result")

buttons = pl.read_lines("input/day05.txt").select(
    button=pl.lit(None, dtype=Button).append(
        pl.first()
        .str.split(" ")
        .explode()
        .map_elements(parse_button, return_dtype=Button)
    )
)

df1 = (
    buttons.join(buttons, how="cross", suffix="2")
    .join(buttons, how="cross", suffix="3")
    .with_columns(result=apply_button(pl.lit(0), button))
    .with_columns(result=apply_button(result, button2))
    .with_columns(result=apply_button(result, button3))
)

ans1 = df1.select(result).unique().sum().item()

print("Answer 1:", ans1)

df = pl.DataFrame({"result": [0]})
seen = df
execute = apply_button(result, button)

while not df.is_empty():
    df = (
        df.join(buttons, how="cross")
        .select(result=execute)
        .filter(result <= 9999)
        .unique(result)
        .join(seen, on=result, how="anti")
    )
    seen = pl.concat([seen, df])

ans2 = seen.select(result.sum()).item()

print("Answer 2:", ans2)
