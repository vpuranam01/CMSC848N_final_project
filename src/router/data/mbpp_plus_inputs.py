"""Turn MBPP+ test inputs from their JSON form back into the Python types the
functions expect.

JSON has no tuples, sets or complex numbers, so MBPP+ stores them as lists
and strings; EvalPlus converts them back per task before calling the
function. This follows EvalPlus's `mbpp_deserialize_inputs`. Every
conversion is checked against each task's `contract` (its input-type
asserts) by `router.data.mbpp_plus.check_input_contracts`, so a wrong entry
here shows up as a contract failure rather than as silently mislabeled
answers.

This module must stay self-contained (standard library only): its source
is embedded into every MBPP+ test program, which runs in the sandbox
without the `router` package.
"""


def _all_tuples(x):
    if isinstance(x, list):
        return tuple(_all_tuples(i) for i in x)
    return x


def deserialize_inputs(task_num, inputs):
    """`task_num` is the number in "Mbpp/<n>"; `inputs` is a list of
    argument lists. Returns the converted list of argument lists."""
    t = task_num
    if t in (2, 116, 132, 143, 222, 261, 273, 394, 399, 421, 424, 429, 470, 560,
             579, 596, 616, 630, 726, 740, 744, 809):
        return [[tuple(a) for a in inp] for inp in inputs]
    if t in (63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780):
        return [[[tuple(x) for x in a] for a in inp] for inp in inputs]
    if t in (75, 413, 444, 753):
        return [[[tuple(x) for x in inp[0]]] + list(inp[1:]) for inp in inputs]
    if t in (106, 750):
        return [[inp[0], tuple(inp[1])] + list(inp[2:]) for inp in inputs]
    if t == 115:
        return [[[set(x) if isinstance(x, list) else {} for x in inp[0]]] for inp in inputs]
    if t == 124:
        return [[float(inp[0]), complex(inp[1])] for inp in inputs]
    if t in (250, 405, 446, 617, 720, 763, 808):
        return [[tuple(inp[0])] + list(inp[1:]) for inp in inputs]
    if t in (259, 401, 445):
        return [[tuple(tuple(x) for x in a) for a in inp] for inp in inputs]
    if t == 278:
        return [[tuple(tuple(x) if isinstance(x, list) else x for x in inp[0])] for inp in inputs]
    if t == 307:
        return [[tuple(inp[0])] + list(inp[1:]) for inp in inputs]
    if t == 722:
        return [[{k: tuple(v) for k, v in inp[0].items()}] + list(inp[1:]) for inp in inputs]
    if t == 252:
        return [[complex(inp[0])] for inp in inputs]
    if t in (580, 615, 791):
        return [list(_all_tuples(inp)) for inp in inputs]
    return inputs
