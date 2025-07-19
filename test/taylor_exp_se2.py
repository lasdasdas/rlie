import sympy
from sympy import symbols, cos, sin, pprint, series

t = symbols("t")
p1, p2 = symbols("p1 p2")

f_expr1 = sin(t) / t
f_expr2 = (1.0 - cos(t)) / t
f_expr3 = (t * p1 - p2 + p2 * cos(t) - p1 * sin(t)) / (t * t)
f_expr4 = (cos(t) - 1.0) / t
f_expr5 = sin(t) / t
f_expr6 = (t * p2 + p1 - p1 * cos(t) - p2 * sin(t)) / (t * t)
f_expr7 = sympy.Number(0.0)
f_expr8 = sympy.Number(0.0)
f_expr9 = sympy.Number(1.0)


def proc_func(expr, var, x0=0, n=3):
    s = expr.series(var, x0=x0, n=n)
    pprint(s.removeO())


proc_func(f_expr1, t)
proc_func(f_expr2, t)
proc_func(f_expr3, t)
proc_func(f_expr4, t)
proc_func(f_expr5, t)
proc_func(f_expr6, t)
proc_func(f_expr7, t)
proc_func(f_expr8, t)
proc_func(f_expr9, t)
