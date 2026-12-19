"""Runs an accuracy evaluation script of the submitted tables (eval_v3_acc.py, eval_sota_acc.py) with its
scenario list restricted to the six training histories, because the label variants are not retrained for "lowwind" and "summer".
The source of the script is read, the one line with the scenario list is replaced (the replacement must match exactly once) and the
result is executed with the given arguments; nothing else differs from the original script.
Usage: python -I rev1_ret_evalx.py <script.py> <arguments of the script ...>"""
import sys, os
path = os.path.abspath(sys.argv[1]); src = open(path).read()
old = 'SCEN = ["w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer"]'; new = 'SCEN = ["w2", "m1", "m3", "m6", "m12", "full"]'
assert src.count(old) == 1, f"scenario list not found exactly once in {path}"
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(path))
exec(compile(src.replace(old, new), path, "exec"), {"__name__": "__main__", "__file__": path})
