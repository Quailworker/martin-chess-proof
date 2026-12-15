"""Make the tournament file from a development quail.cpp: drop the training-data generator, turn MopUp on by default.
usage: python nnue/make_submission.py IN.cpp OUT.cpp"""
import sys

s = open(sys.argv[1]).read()
a = s.index("// ================================================================ training data (NNUE)")
b = s.index("// ================================================================ UCI")
s = s[:a] + s[b:]
a = s.index('        } else if (cmd == "gendata"')
b = s.index('        } else if (cmd == "eval")')
s = s[:a] + s[b:]
for old, new in [("bool optMopUp = false", "bool optMopUp = true"),
                 ('option name MopUp type check default false', 'option name MopUp type check default true')]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(sys.argv[2], "w").write(s)
print(f"{sys.argv[2]}: {len(s.encode())} bytes")
