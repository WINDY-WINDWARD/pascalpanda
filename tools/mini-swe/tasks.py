"""Task set for the mini SWE bench.

Each task has a spec shown to the model, a seed workspace, and a hidden test
file that is copied in only at scoring time. Stdlib only, no network.

A task passes when `python tests.py` exits 0 inside the workspace copy.
"""

TASKS = {
    "median": {
        "spec": """Fix `stats.py` in the current directory.

`median(values)` must return a float:
- odd count: the middle value as float
- even count: the mean of the two middle values
- empty list: raise ValueError

The file already exists and is buggy. Keep the function name and signature.""",
        "seed": {
            "stats.py": """def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2]
""",
        },
        "tests": """import stats

assert stats.median([3, 1, 2]) == 2.0
assert stats.median([4, 1, 3, 2]) == 2.5
assert stats.median([5]) == 5.0
assert stats.median([2, 2, 2, 2]) == 2.0
assert stats.median([-1, 0, 10, 3]) == 1.5
try:
    stats.median([])
except ValueError:
    pass
else:
    raise SystemExit("empty list must raise ValueError")
print("OK")
""",
    },
    "splitpath": {
        "spec": """Write `paths.py` with one function.

`split_path(p)` returns a list of path segments:
- split on "/" and on "\\"
- drop empty segments, so "/a/b//c/" -> ["a", "b", "c"]
- "" -> []
- keep drive letters, so "C:\\\\x" -> ["C:", "x"]

Use only the standard library.""",
        "seed": {
            "paths.py": """def split_path(p):
    return p.split("/")
""",
        },
        "tests": """import paths

assert paths.split_path("/a/b//c/") == ["a", "b", "c"]
assert paths.split_path("a\\\\b") == ["a", "b"]
assert paths.split_path("") == []
assert paths.split_path("one") == ["one"]
assert paths.split_path("C:\\\\x") == ["C:", "x"]
assert paths.split_path("a/b\\\\c") == ["a", "b", "c"]
print("OK")
""",
    },
    "csvline": {
        "spec": """Write `csvx.py` with one function.

`parse_line(s)` splits one CSV record into a list of fields:
- fields are separated by commas
- a field wrapped in double quotes may contain commas
- inside a quoted field, a doubled quote ("") means one literal quote
- empty fields are kept, so ",," -> ["", "", ""]

Use only the standard library. Do not use the csv module.""",
        "seed": {
            "csvx.py": """def parse_line(s):
    return s.split(",")
""",
        },
        "tests": """import csvx

assert csvx.parse_line("a,b,c") == ["a", "b", "c"]
assert csvx.parse_line('"a,b",c') == ["a,b", "c"]
assert csvx.parse_line('"he said ' + '""hi""' + '",2') == ['he said "hi"', "2"]
assert csvx.parse_line(",,") == ["", "", ""]
assert csvx.parse_line('"",""') == ["", ""]
assert csvx.parse_line("") == [""]
print("OK")
""",
    },
    "roman": {
        "spec": """Write `roman.py` with two functions.

`to_roman(n)` converts an int in 1..3999 to an uppercase Roman numeral string.
`from_roman(s)` converts a valid Roman numeral string back to an int.
Both must raise ValueError for invalid input: n out of range, or a string that
is not a canonical numeral (for example "IIII" or "").

Standard values: I 1, V 5, X 10, L 50, C 100, D 500, M 1000.
e.g. to_roman(1994) == "MCMXCIV".""",
        "seed": {
            "roman.py": """def to_roman(n):
    return ""


def from_roman(s):
    return 0
""",
        },
        "tests": """import roman

assert roman.to_roman(4) == "IV"
assert roman.to_roman(9) == "IX"
assert roman.to_roman(1994) == "MCMXCIV"
assert roman.to_roman(3999) == "MMMCMXCIX"
assert roman.from_roman("IV") == 4
assert roman.from_roman("MCMXCIV") == 1994
for n in [1, 2, 4, 9, 14, 40, 90, 400, 900, 1666, 3999]:
    assert roman.from_roman(roman.to_roman(n)) == n, n
for bad in ["IIII", "", "ABC", "MMMM"]:
    try:
        roman.from_roman(bad)
    except ValueError:
        pass
    else:
        raise SystemExit("from_roman must reject " + repr(bad))
for bad in [0, 4000, -3]:
    try:
        roman.to_roman(bad)
    except ValueError:
        pass
    else:
        raise SystemExit("to_roman must reject " + repr(bad))
print("OK")
""",
    },
    "wordfreq": {
        "spec": """Write `wf.py` with one function.

`top_k(text, k)` counts words and returns the k most common as a list of
(word, count) tuples:
- lower-case every word
- split on whitespace
- strip leading and trailing characters that are not letters or digits
- ignore words that become empty after stripping
- sort by count descending, then by word ascending
- return fewer than k pairs when there are fewer distinct words

Example: top_k("a b a c b a", 2) == [("a", 3), ("b", 2)]""",
        "seed": {
            "wf.py": """def top_k(text, k):
    return []
""",
        },
        "tests": """import wf

assert wf.top_k("a b a c b a", 2) == [("a", 3), ("b", 2)]
assert wf.top_k("Hi, hi! there", 1) == [("hi", 2)]
assert wf.top_k("", 3) == []
assert wf.top_k("x y", 5) == [("x", 1), ("y", 1)]
assert wf.top_k("b b a a c", 3) == [("a", 2), ("b", 2), ("c", 1)]
assert wf.top_k("--ok-- ok", 1) == [("ok", 2)]
print("OK")
""",
    },
}
