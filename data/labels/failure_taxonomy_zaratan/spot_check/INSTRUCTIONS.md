# Failure taxonomy spot check

`spot_check.csv` has 30 problems, chosen at random (9 HumanEval, 21 MBPP+),
where the 1.5B model fails and the 7B passes. Each row shows the problem, the
reference solution, the 1.5B's code and the error from the hidden tests.
The labels to check against are not in this file.

**For each row, put one of these in `human_category`:**

| Category | Use it when |
|---|---|
| `spec_comprehension` | The code solves a different problem from the one asked, or drops/inverts a requirement the problem states (e.g. "largest", "odd only", "distinct", an output format), or assumes a simpler input format than the problem shows. |
| `implementation` | The code tries to do the right thing but the logic is wrong: a wrong formula, a broken loop, a missed edge case such as empty input or zero. |
| `dependency` | The code calls something that doesn't exist: a missing import or an undefined helper function. |
| `other` | None of the above. |

If the code has several bugs, pick the one that causes most of the failures.
If the bug matches something the problem states or its example shows, prefer
`spec_comprehension`. Use `notes` for anything unclear (e.g. "the problem is
ambiguous").

It should take about 30 minutes. Don't look up the existing labels until
you're done. When finished, push the file or send it to Akhilesh, and the
agreement will be computed against the existing labels.
