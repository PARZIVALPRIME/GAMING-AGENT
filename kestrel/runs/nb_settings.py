import json
import sys


def text(p):
    return "".join("".join(x["source"]) for x in json.load(open(p, encoding="utf-8"))["cells"])


s, f = text(sys.argv[1]), text(sys.argv[2])
for k in ['"MAXREQ": 2,', '"MAXREQ": 3,', '"use_score_sensor": False', '"use_score_sensor": True',
          '"use_epoch_bandit": False', '"use_score_fix": True', '"kernel_trial_s": 45', '"use_tactic_gate": True']:
    print(f"{k:30s} safe={k in s}  full={k in f}")
