"""The experiments' plans (script/plans/<experiment>.tsv: what to run) and the paper's measured values
(script/reference/<experiment>.tsv: what the paper measured), as lists of rows (dicts of strings).
  table(path)                  the rows of a TSV file whose comment lines start with '#'
  plans(name)                  script/plans/<name>.tsv
  values(name)                 script/reference/<name>.tsv
  joined(name, keys)           the plan's rows, each with its reference row's values as paper_<column>, matched on
                               keys (a plan column, or setting: the plan row's name)
"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))


def table(path):
    return list(csv.DictReader((l for l in open(path) if not l.startswith("#")), delimiter="\t"))


def plans(name):
    return table(f"{HERE}/../plans/{name}.tsv")


def values(name):
    return table(f"{HERE}/../reference/{name}.tsv")


def key(row, keys):
    return tuple(row["plan_row"].split()[0] if k == "setting" and "setting" not in row else row[k] for k in keys)


def joined(name, keys):
    ref = {key(r, keys): r for r in values(name)}
    rows = plans(name)
    for p in rows:
        r = ref[key(p, keys)]
        p.update({f"paper_{c}": v for c, v in r.items() if c not in keys})
    return rows
