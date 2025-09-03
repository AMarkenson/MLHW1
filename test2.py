from part1 import *
import numpy as np
import sys

def childPrint(node):
    if node is None:
        return
    print("Node:")
    print("X: " + str(node.X))
    print("Y: " + str(node.Y))
    print("i: " + str(node.i))
    print("C: " + str(node.C))
    print("isleaf: " + str(node.isleaf))
    print("p: " + str(node.p))
    if node.C is None:
        return
    for child in node.C.values():
        childPrint(child)

X, Y = Tree.load_dataset()

#print("X: " + str(X))
#print("Y: " + str(Y))

t = Tree.train(X,Y) 

# print(t)
# print(t.C)
# childPrint(t)

Y_predict = Tree.predict(t,X)

def print_tree(tree):
    if tree is None:
        return
    if tree.isleaf:
        print("Leaf Node:")
        print("Predicted Class: " + str(tree.p) + "\n")
    else:
        print("Decision Node:")
        print("Attribute Index: " + str(tree.i) + "\n")
        for key, child in tree.C.items():
            print("Attribute Value: " + str(key))
            print_tree(child)
print_tree(t)
#print_tree(t.C["2001 to 3000"])

#print(t.C["1500 to 2000"].p)

# print("Y_predict: " + str(Y_predict))
# print("Y: " + str(Y))
idx = 2

for i in range(len(Y)):
    if Y[i] != Y_predict[i]:
        print("\033[91m" + Y[i] + "\033[0m  Line:" + str(idx), end = "")
    else:
        print(Y[i], end = "")
    print("       " + str(Y_predict[i]))
    idx += 1

accuracy = sum(Y==Y_predict)/42. # training accuracy of 42 training samples
print(accuracy * 42)
# print("Accuracy: " + str(accuracy))



# t = Tree.train(X[:,::2],Y[::2]) 
# # test on the other half
# Y_predict = Tree.predict(t,X[:,1::2]) 
# accuracy = sum(Y[1::2]==Y_predict)/21. 
# print( 'test accuracy:', accuracy)