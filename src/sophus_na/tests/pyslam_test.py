from graphslam.graph import Graph
import os
import sys


os.chdir(os.path.dirname(os.path.abspath(__file__)))

g = Graph.from_g2o("../io/data/MIT_simple.g2o")

l = g._edges
print(l)
e = l[1].estimate
j = l[0]._calc_jacobian(e,3,0)
print(j)

g._initialize()
print()
g.optimize(max_iter=1)
# g.calc_chi2(max_iter=1)
print("hessian")
print(g._hessian)
