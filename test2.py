from part1 import *
import numpy as np
import sys

print("start")
y = np.array([2., 2.])
Tree.entropy(y)
print("\n\n\n")
x = np.array(['orange', 'apple', 'banana'])
Tree.entropy(x)

y = np.array([0.,1.,0.,1.])
x = np.array([1.,4.,1.,4.])
##ce = Tree.conditional_entropy(y,x)
##print("conditional entropy:", ce)