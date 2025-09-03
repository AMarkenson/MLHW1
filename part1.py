import math
import numpy as np
from collections import Counter
# Note: please don't add any new package, you should solve this problem using only the packages above.
# However, importing the Python standard library is allowed: https://docs.python.org/3/library/
import copy

#-------------------------------------------------------------------------
'''
    Part 1: Decision Tree (with Discrete Attributes) -- 60 points --
    In this problem, you will implement the decision tree method for classification problems.
    You could test the correctness of your code by typing `pytest -v test1.py` in the terminal.
'''

#-----------------------------------------------
class Node:
    '''
        Decision Tree Node (with discrete attributes)
        Inputs: 
            X: the data instances in the node, a numpy matrix of shape p by n.
               Each element can be int/float/string.
               Here n is the number data instances in the node, p is the number of attributes.
            Y: the class labels, a numpy array of length n.
               Each element can be int/float/string.
            i: the index of the attribute being tested in the node, an integer scalar 
            C: the dictionary of attribute values and children nodes. 
               Each (key, value) pair represents an attribute value and its corresponding child node.
            isleaf: whether or not this node is a leaf node, a boolean scalar
            p: the label to be predicted on the node (i.e., most common label in the node).
    '''
    def __init__(self,X,Y, i=None,C=None, isleaf= False,p=None):
        self.X = X
        self.Y = Y
        self.i = i
        self.C= C
        self.isleaf = isleaf
        self.p = p

#-----------------------------------------------
class Tree(object):
    '''
        Decision Tree (with discrete attributes). 
        We are using ID3(Iterative Dichotomiser 3) algorithm. So this decision tree is also called ID3.
    '''
    #--------------------------
    @staticmethod
    def entropy(Y):
        '''
            Compute the entropy of a list of values.
            Input:
                Y: a list of values, a numpy array of int/float/string values.
            Output:
                e: the entropy of the list of values, a float scalar
            Hint: you could use collections.Counter.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        counts = Counter(Y)
        e = 0
        total = sum(counts.values())
        for i in counts:
            p = counts.get(i) / total
            e -= p * math.log2(p) if p > 0 else 0
        #########################################
        return e 
    
    
            
    #--------------------------
    @staticmethod
    def conditional_entropy(Y,X):
        '''
            Compute the conditional entropy of y given x. The conditional entropy H(Y|X) means average entropy of children nodes, given attribute X. Refer to https://en.wikipedia.org/wiki/Information_gain_in_decision_trees
            Input:
                X: a list of values , a numpy array of int/float/string values. The size of the array means the number of instances/examples. X contains each instance's attribute value. 
                Y: a list of values, a numpy array of int/float/string values. Y contains each instance's corresponding target label. For example X[0]'s target label is Y[0]
            Output:
                ce: the conditional entropy of y given x, a float scalar
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        ce = 0
        for v in np.unique(X):
            Yv = Y[X == v]
            p = Yv.shape[0] / Y.shape[0]
            ce += p * Tree.entropy(Yv)
        #########################################
        return ce
    
    


    #--------------------------
    @staticmethod
    def information_gain(Y,X):
        '''
            Compute the information gain of y after spliting over attribute x
            InfoGain(Y,X) = H(Y) - H(Y|X) 
            Input:
                X: a list of values, a numpy array of int/float/string values.
                Y: a list of values, a numpy array of int/float/string values.
            Output:
                g: the information gain of y after spliting over x, a float scalar
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        g = Tree.entropy(Y) - Tree.conditional_entropy(Y, X)


 
        #########################################
        return g


    #--------------------------
    @staticmethod
    def best_attribute(X,Y):
        '''
            Find the best attribute to split the node. 
            Here we use information gain to evaluate the attributes. 
            If there is a tie in the best attributes, select the one with the smallest index.
            Input:
                X: the feature matrix, a numpy matrix of shape p by n. 
                   Each element can be int/float/string.
                   Here n is the number data instances in the node, p is the number of attributes.
                Y: the class labels, a numpy array of length n. Each element can be int/float/string.
            Output:
                i: the index of the attribute to split, an integer scalar
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        best_gain = 0
        i = 0
        for x in range(X.shape[0]):
            gain = Tree.information_gain(Y, X[x])
            if gain > best_gain:
                best_gain = gain
                i = x
        #########################################
        return i

        
    #--------------------------
    @staticmethod
    def split(X,Y,i):
        '''
            Split the node based upon the i-th attribute.
            (1) split the matrix X based upon the values in i-th attribute
            (2) split the labels Y based upon the values in i-th attribute
            (3) build children nodes by assigning a submatrix of X and Y to each node
            (4) build the dictionary to combine each  value in the i-th attribute with a child node.
    
            Input:
                X: the feature matrix, a numpy matrix of shape p by n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the node, p is the number of attributes.
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
                i: the index of the attribute to split, an integer scalar
            Output:
                C: the dictionary of attribute values and children nodes. 
                   Each (key, value) pair represents an attribute value and its corresponding child node.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        C = {}
        unique_values = np.unique(X[i])
        for v in unique_values:
            indices = np.where(X[i] == v)[0]
            Xv = X[:, indices]
            Yv = Y[indices]
            C[v] = Node(Xv, Yv)
        #########################################
        return C

    #--------------------------
    @staticmethod
    def stop1(Y):
        '''
            Test condition 1 (stop splitting): whether or not all the instances have the same label. 
    
            Input:
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
            Output:
                s: whether or not Conidtion 1 holds, a boolean scalar. 
                True if all labels are the same. Otherwise, false.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        s = len(np.unique(Y)) == 1


        
        #########################################
        return s
    
    #--------------------------
    @staticmethod
    def stop2(X):
        '''
            Test condition 2 (stop splitting): whether or not all the instances have the same attribute values. 
            Input:
                X: the feature matrix, a numpy matrix of shape p by n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the node, p is the number of attributes.
            Output:
                s: whether or not Conidtion 2 holds, a boolean scalar. 
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        s = True
        for i in range(X.shape[0]):
            if len(np.unique(X[i])) > 1:
                s = False
                break

        #########################################
        return s
    
            
    #--------------------------
    @staticmethod
    def most_common(Y):
        '''
            Get the most-common label from the list Y. 
            Input:
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the node.
            Output:
                y: the most common label, a scalar, can be int/float/string.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        y = None
        max_count = 0
        for label in np.unique(Y):
            count = np.sum(Y == label)
            if count > max_count:
                max_count = count
                y = label
        #########################################
        return y
    
    
    #--------------------------
    @staticmethod
    def build_tree(t):
        '''
            Recursively build tree nodes.
            Input:
                t: a node of the decision tree, without the subtree built.
                t.X: the feature matrix, a numpy float matrix of shape p by n.
                   Each element can be int/float/string.
                    Here n is the number data instances, p is the number of attributes.
                t.Y: the class labels of the instances in the node, a numpy array of length n.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        if Tree.stop1(t.Y):
            t.isleaf = True
            if t.p is None: t.p = Tree.most_common(t.Y)
            return

        if Tree.stop2(t.X):
            t.isleaf = True
            if t.p is None: t.p = Tree.most_common(t.Y)
            return

        # Find the best attribute to split on
        best_attr = Tree.best_attribute(t.X, t.Y)
        t.i = best_attr
        t.p = t.Y[best_attr]
        t.isleaf = False

        C = Tree.split(t.X, t.Y, best_attr)
        for key, value in C.items():
            value.p = Tree.most_common(value.Y)
        D = {}
        # Split the data into subsets
        for key, value in C.items():
            #print("key: " + str(key))
            #print("p: " + str(value.p))
            child = Node(X=value.X, Y=value.Y, p=value.p)
            Tree.build_tree(child)
            D[key] = child
        #if ("1500 to 2000" in D):
            #print("Testing:    " + D["1500 to 2000"].p)
            #print("leaf: " + str(D["1500 to 2000"].isleaf))
        t.C = D
        #print(t.C)
        #########################################
    
    
    #--------------------------
    @staticmethod
    def train(X, Y):
        '''
            Given a training set, train a decision tree. 
            Input:
                X: the feature matrix, a numpy matrix of shape p by n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the training set, p is the number of attributes.
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
            Output:
                t: the root of the tree.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        t = Node(X=X, Y=Y)
        Tree.build_tree(t)
        #########################################
        return t
    
    
    
    #--------------------------
    @staticmethod
    def inference(t,x):
        '''
            Given a decision tree and one data instance, infer the label of the instance recursively. 
            Input:
                t: the root of the tree.
                x: the attribute vector, a numpy vectr of shape p.
                   Each attribute value can be int/float/string.
            Output:
                y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        '''
        y = t.p
        if t.isleaf:
            #if ("1500 to 2000" in t.C): print("Testing in inference:    " + t.C["1500 to 2000"].p)
            #print(x[t.i][0])
            #print(t.p)
            temp = copy.deepcopy(x)
            key = None
            if t.C is not None:
                for k in t.C.keys():
                    if k in temp:
                        key = k
                        break
            #print(key)
            if(key is None): return None
            if(key in x):
                #print("test")
                y = t.C.get(key).p
                #print(y)
                return y
            return y
        else:
            for key, child in t.C.items():
                newT = copy.deepcopy(child)
                if child.C is not None: newT.C = copy.deepcopy(child.C)
                newT.i = copy.deepcopy(child.i)
                #print(newT.C)
                #print(newT.p)
                if child.p is not None:
                    newT.p = copy.deepcopy(child.p)
                #print(Tree.inference(newT, x))
                print(child.i)
                newX = copy.deepcopy(x[child.i])

                if(Tree.inference(newT, newX) is not None):
                    print("newX: " + str(newX))
                    return Tree.inference(newT, newX)'''
        y = t.p
        if t.isleaf:
            return y
        remaining = []
        for row in t.C.keys():
            if row == x[t.i]:
                y = t.C[row].p
                if t.C[row].isleaf:
                    return y
                else:
                    return Tree.inference(t.C[row], x)
            else:
                remaining.append(row)
        print("Remaining: " + str(remaining))
        #########################################
        return y
    
    #--------------------------
    @staticmethod
    def predict(t,X):
        '''
            Given a decision tree and a dataset, predict the labels on the dataset. 
            Input:
                t: the root of the tree.
                X: the feature matrix, a numpy matrix of shape p by n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the dataset, p is the number of attributes.
            Output:
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        Y = np.empty(X.shape[1], dtype=object)

        for i in range(X.shape[1]):
            Y[i] = Tree.inference(t, X[:, i])

        #########################################
        return Y



    #--------------------------
    @staticmethod
    def load_dataset(filename = 'data1.csv'):
        '''
            Load dataset 1 from the CSV file: 'data1.csv'. 
            The first row of the file is the header (including the names of the attributes)
            In the remaining rows, each row represents one data instance.
            The first column of the file is the label to be predicted.
            In remaining columns, each column represents an attribute.
            Input:
                filename: the filename of the dataset, a string.
            Output:
                X: the feature matrix, a numpy matrix of shape p by n.
                   Each element can be int/float/string.
                   Here n is the number data instances in the dataset, p is the number of attributes.
                Y: the class labels, a numpy array of length n.
                   Each element can be int/float/string.
        '''
        #########################################
        ## INSERT YOUR CODE HERE
        data = np.loadtxt(filename, delimiter=',', dtype=str, skiprows=1)
        X = data[:, 1:].T
        Y = data[:, 0]
        #########################################
        return X,Y



