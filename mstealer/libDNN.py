#!/usr/bin/env python3

import struct
from matplotlib import pyplot as plt
import numpy as np
from mpmath import *
mp.dps = 60

###
# Misc functions
###

def is_equal(x,y, tolerance=1e-12):
    '''
    Returns True if two floats are equal up to some approximation, False otherwise.
    Note: in some cases, this is indeed required due to the approximations with floats.
    '''
    return abs(x - y) < tolerance

def convert_to_float64(val):
    return struct.unpack('<d', struct.pack("<d", val))[0]

def convert_to_float32(val):
    return struct.unpack('<f', struct.pack("<f", val))[0]

def get_signature_correlation(x,y):
    '''
    Signatures are arrays [ 1, a0, a1, ... ]
    Computes the correlation between two such objects however since these
    signatures might be incomplete, we only considere the non 0 coefficients.
    '''

    assert len(x) == len(y)
    rmsdiff = 0.0
    nr_elts = 0
    for i in range(len(x)):
        if np.abs(x[i]) != 0.0 and np.abs(y[i]) != 0.0:
            nr_elts += 1
            rmsdiff += (np.abs(x[i]) - np.abs(y[i])) ** 2
    return np.sqrt(rmsdiff) / nr_elts

###
# Linear Algebra related functions
###

def hamming_weight(V):
    '''
    Computes the hamming weight of a vector.
    '''
    weight = 0
    for i in range(len(V)):
        if V[i]:
            weight+=1
    return weight

def get_mat_layer_i(dnn_obj, layer_id, with_inv=False):
    '''
    Computes the affine parameters Mi,Bi for given layer i.
    Also returns the corresponding Mi^-1.
    '''
    neurons_i = list(map(lambda x: x[0], dnn_obj.get_neurons(layer_id)))
    weights_ijk = [ [ convert_to_float64(weight_jk) for weight_jk in neuron_j ] for neuron_j in neurons_i ]
    Bi = np.array(list(map(lambda x: x[1], dnn_obj.get_neurons(layer_id))), dtype=np.float64)
    Mi = np.array(weights_ijk, dtype=np.float64).transpose()
    Mi_inv = None
    if with_inv:
        Mi_inv = np.linalg.inv(Mi)
    return Mi, Bi, Mi_inv

def gen_Li_funcs(dnn_obj, layer_id):
    '''
    Computes the affine function of a specific layer i.
    Also computes its inverse.
    '''
    Mi, Bi, Mi_inv = get_mat_layer_i(dnn_obj, layer_id, with_inv=True)

    def invert_layer_template(X,dummy=None):
        Xm1 = np.matmul(np.array(X)-Bi, Mi_inv)
        return dnn_obj.create_point(Xm1.tolist())

    def apply_layer_template(X,dummy=None):
        Y = np.matmul(np.array(X), Mi)+Bi
        return dnn_obj.create_point(Y.tolist())

    return apply_layer_template, invert_layer_template, (Mi, Bi, Mi_inv)

def get_func_composite(dnn_obj, current_layer):
    '''
    Computes the affine function emulating all the functions up to the
    current_layer.
    Also computes its inverse.
    '''
    L = [ gen_Li_funcs(dnn_obj, layer_id) for layer_id in range(current_layer) ]

    def apply_layer_template(X,dummy=None):
        for i in range(current_layer):
            X = L[i][0](list(X))
        return dnn_obj.create_point(list(X))

    def invert_layer_template(X,dummy=None):
        for i in range(current_layer):
            X = L[::-1][i][1](list(X))
        return dnn_obj.create_point(list(X))

    return apply_layer_template, invert_layer_template

def get_linear_function(dnn_obj, Xi, radius=1, epsilon=0.5):
    '''
    Returns the (Fi,Bi) in the area around Xi.
    Calculation is performed by using a radius parameter that could
    be tweaked.
    '''

    Fi = []
    input_dimension = dnn_obj.get_input_dimension()
    for i in range(input_dimension):

        Ei = dnn_obj.get_Ei(i,input_dimension)
        epsEi = radius*Ei
        if not dnn_obj.check_linearity(Xi, epsEi):
            return None, None

        Y0 = mpf(dnn_obj.F(Xi-2*epsilon*Ei)[0])
        Y1 = mpf(dnn_obj.F(Xi-1*epsilon*Ei)[0])
        Y2 = mpf(dnn_obj.F(Xi+1*epsilon*Ei)[0])
        Y3 = mpf(dnn_obj.F(Xi+2*epsilon*Ei)[0])
        wi = (-Y3+8*Y2-8*Y1+Y0)
        Fi.append(convert_to_float64(wi/(12*epsilon)))

    s = mpf(0.0)
    for i in range(len(list(Xi))):
        s += mpf(list(Xi)[i])*mpf(Fi[i])
    Bi = convert_to_float64(mpf(dnn_obj.F(Xi)[0])-s)
    return Fi, Bi

###
# Main classes
###


class DnnAttack:

    def __init__(self, seed):
        self.model = None
        self.seed = seed
        self.dnn_instances_loaders = {
            0: self.create_static_instance_HL0,
            1: self.create_static_instance_HL1,
            2: self.create_static_instance_HL2,
            3: self.create_static_instance_HL3,
            4: self.create_static_instance_HL4,
            22: self.create_static_instance_HL22,
            23: self.create_static_instance_HL23,
            24: self.create_static_instance_HL24,
            25: self.create_static_instance_HL25,
            26: self.create_static_instance_HL26,
            27: self.create_static_instance_HL27,
            30: self.create_static_instance_HL30,
            31: self.create_static_instance_HL31,
            50: self.create_static_instance_HL50,
            51: self.create_static_instance_HL51,
            52: self.create_static_instance_HL52,
            60: self.create_static_instance_HL60,
            61: self.create_static_instance_HL61,
            62: self.create_static_instance_HL62,
        }
        self.instance =  None

    def __eq__(self, other):
        if not type(self) == type(other):
            print("err: comparing 2 different objects, likely a bug.")
            return False

        if self.instance != other.instance:
            print(f"err: not the same instance! {self.instance} vs {other.instance}")
            return False

        n1 = self.get_nr_layers()
        n2 = other.get_nr_layers()
        if n1 != n2:
            print(f"err: not the same number of layers! ({n1} vs {n2})")
            return False

        for i in range(self.get_nr_layers()):
            f1 = self.get_activation_function(i, as_str=True)
            f2 = other.get_activation_function(i, as_str=True)
            if f1 != f2:
                print(f"err: different activation functions at layer {i}. ({f1} vs {f2})")
                return False

        return True

    ###
    # Getters / Setters
    ###

    def get_seed(self):
        return self.seed

    def set_seed(self, seed):
        self.seed = seed
        np.random.seed(seed)

    ###
    # Derivatives / differentials
    ###


    def compute_differential_order_2(self, Xi, EpsilonVec, nr_left_points=5):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        Yi = self.F(Xi)
        P = []
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
            P.append(-(nr_left_points-i)*EpsilonVec.norm())
        P.append(0)
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))
            P.append((1+i)*EpsilonVec.norm())

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        # Note: Practically it does not change if nr_left_points = 2 or 5.
        i = nr_left_points
        h = EpsilonVec.norm()
        if nr_left_points == 5:
            df2_xi = (8*f[i-5]-125*f[i-4]+1000*f[i-3]-6000*f[i-2]+42000*f[i-1]-73766*f[i+0]+42000*f[i+1]-6000*f[i+2]+1000*f[i+3]-125*f[i+4]+8*f[i+5])#/(25200*1.0*h**2)
        if nr_left_points == 4:
            df2_xi = (-9*f[i-4]+128*f[i-3]-1008*f[i-2]+8064*f[i-1]-14350*f[i+0]+8064*f[i+1]-1008*f[i+2]+128*f[i+3]-9*f[i+4])#/(5040*1.0*h**2)
        elif nr_left_points == 2:
            df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)

        # TODO. To remove later.
        # ~ from scipy.interpolate import lagrange
        # ~ from scipy.polynomials import derivat
        # ~ p = lagrange(P, list(map(lambda x :x[0], f)))
        # ~ dpdx = p.deriv(m=2)
        # ~ print(p, dpdx)
        # ~ print(dpdx)
        # ~ print(f)
        # ~ print(P)

        return df2_xi[0]

    def compute_differential_order_23(self, Xi, EpsilonVec, nr_left_points=3):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points >= 3
        Yi = self.F(Xi)
        P = []
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
            P.append(-(nr_left_points-i)*EpsilonVec.norm())
        P.append(0)
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))
            P.append((1+i)*EpsilonVec.norm())

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        # Note: Practically it does not change if nr_left_points = 2 or 5.
        i = nr_left_points
        h = EpsilonVec.norm()
        if nr_left_points == 5:
            df2_xi = (8*f[i-5]-125*f[i-4]+1000*f[i-3]-6000*f[i-2]+42000*f[i-1]-73766*f[i+0]+42000*f[i+1]-6000*f[i+2]+1000*f[i+3]-125*f[i+4]+8*f[i+5])#/(25200*1.0*h**2)
            df3_xi = (205*f[i-5]-2522*f[i-4]+14607*f[i-3]-52428*f[i-2]+70098*f[i-1]+0*f[i+0]-70098*f[i+1]+52428*f[i+2]-14607*f[i+3]+2522*f[i+4]-205*f[i+5])#/(30240*1.0*h**3)
        if nr_left_points == 4:
            df2_xi = (-9*f[i-4]+128*f[i-3]-1008*f[i-2]+8064*f[i-1]-14350*f[i+0]+8064*f[i+1]-1008*f[i+2]+128*f[i+3]-9*f[i+4])#/(5040*1.0*h**2)
            df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)
        elif nr_left_points == 3:
            df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)
            df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)

        return df2_xi[0], df3_xi[0]

    def compute_differentials_order_12(self, Xi, EpsilonVec, nr_left_points=4):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points == 4
        Yi = self.F(Xi)
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        i = nr_left_points
        h = EpsilonVec.norm()

        # ~ df4_xi = (-82*f[i-5]+1261*f[i-4]-9738*f[i-3]+52428*f[i-2]-140196*f[i-1]+192654*f[i+0]-140196*f[i+1]+52428*f[i+2]-9738*f[i+3]+1261*f[i+4]-82*f[i+5])#/(15120*1.0*h**4) # Best
        # ~ df3_xi = (205*f[i-5]-2522*f[i-4]+14607*f[i-3]-52428*f[i-2]+70098*f[i-1]+0*f[i+0]-70098*f[i+1]+52428*f[i+2]-14607*f[i+3]+2522*f[i+4]-205*f[i+5])#/(30240*1.0*h**3)
        # ~ df2_xi = (8*f[i-5]-125*f[i-4]+1000*f[i-3]-6000*f[i-2]+42000*f[i-1]-73766*f[i+0]+42000*f[i+1]-6000*f[i+2]+1000*f[i+3]-125*f[i+4]+8*f[i+5])#/(25200*1.0*h**2)
        # ~ df1_x1 = (-2*f[i-5]+25*f[i-4]-150*f[i-3]+600*f[i-2]-2100*f[i-1]+0*f[i+0]+2100*f[i+1]-600*f[i+2]+150*f[i+3]-25*f[i+4]+2*f[i+5])#/(2520*1.0*h**1)

        df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)
        df1_xi = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2])#/(12*1.0*h**1)

        return df1_xi[0], df2_xi[0]

    def compute_differential_order_123(self, Xi, EpsilonVec, nr_left_points=5):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points >= 3
        Yi = self.F(Xi)
        P = []
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
            P.append(-(nr_left_points-i)*EpsilonVec.norm())
        P.append(0)
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))
            P.append((1+i)*EpsilonVec.norm())

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        # Note: Practically it does not change if nr_left_points = 2 or 5.
        i = nr_left_points
        h = EpsilonVec.norm()
        if nr_left_points == 5:
            df2_xi = (8*f[i-5]-125*f[i-4]+1000*f[i-3]-6000*f[i-2]+42000*f[i-1]-73766*f[i+0]+42000*f[i+1]-6000*f[i+2]+1000*f[i+3]-125*f[i+4]+8*f[i+5])#/(25200*1.0*h**2)
            df3_xi = (205*f[i-5]-2522*f[i-4]+14607*f[i-3]-52428*f[i-2]+70098*f[i-1]+0*f[i+0]-70098*f[i+1]+52428*f[i+2]-14607*f[i+3]+2522*f[i+4]-205*f[i+5])#/(30240*1.0*h**3)
        if nr_left_points == 4:
            df2_xi = (-9*f[i-4]+128*f[i-3]-1008*f[i-2]+8064*f[i-1]-14350*f[i+0]+8064*f[i+1]-1008*f[i+2]+128*f[i+3]-9*f[i+4])#/(5040*1.0*h**2)
            df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)
        elif nr_left_points == 3:
            df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)
            df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)

        df1_x1 = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2])#/(12*1.0*h**1)
        return df1_x1[0], df2_xi[0], df3_xi[0]

    def compute_differentials_order_123(self, Xi, EpsilonVec, nr_left_points=3, inverse_function=None):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points == 3

        def id_function1(x,y,k=0):
            return x

        if inverse_function is None:
            inverse_function = id_function1

        Xi_ = inverse_function(Xi, Xi)
        Yi = self.F(Xi_)

        f = []
        for i in range(nr_left_points):
            Xk = Xi-(nr_left_points-i)*EpsilonVec
            Yk = self.F(inverse_function(Xk,Xi))
            f.append(Yk)

        f.append(Yi)
        for i in range(nr_left_points):
            Xk = Xi+(1+i)*EpsilonVec
            Yk = self.F(inverse_function(Xk,Xi))
            f.append(Yk)

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        i = nr_left_points
        h = EpsilonVec.norm()

        df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)
        df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)
        df1_xi = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2])#/(12*1.0*h**1)

        return df1_xi[0], df2_xi[0], df3_xi[0]

    def compute_differentials_order_1234(self, Xi, EpsilonVec, nr_left_points=4, inverse_function=None):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points == 4

        def id_function1(x,y):
            return x

        if inverse_function is None:
            inverse_function = id_function1

        Xi_ = inverse_function(Xi, Xi)
        Yi = self.F(Xi_)

        f = []
        for i in range(nr_left_points):
            Xk = Xi-(nr_left_points-i)*EpsilonVec
            Yk = self.F(inverse_function(Xk,Xi))
            f.append(Yk)

        f.append(Yi)
        for i in range(nr_left_points):
            Xk = Xi+(1+i)*EpsilonVec
            Yk = self.F(inverse_function(Xk,Xi))
            f.append(Yk)

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        i = nr_left_points
        h = EpsilonVec.norm()

        df4_xi = (7*f[i-4]-96*f[i-3]+676*f[i-2]-1952*f[i-1]+2730*f[i+0]-1952*f[i+1]+676*f[i+2]-96*f[i+3]+7*f[i+4])#/(240*1.0*h**4)
        df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)
        df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])#/(12*1.0*h**2)
        df1_xi = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2])#/(12*1.0*h**1)

        return df1_xi[0], df2_xi[0], df3_xi[0], df4_xi[0]

    def compute_differentials_order_357(self, Xi, EpsilonVec, nr_left_points=4):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points == 4
        Yi = self.F(Xi)
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        i = nr_left_points
        h = EpsilonVec.norm()
        df7_xi = (-1*f[i-4]+6*f[i-3]-14*f[i-2]+14*f[i-1]+0*f[i+0]-14*f[i+1]+14*f[i+2]-6*f[i+3]+1*f[i+4])#/(2*1.0*h**7)
        df5_xi = (-1*f[i-3]+4*f[i-2]-5*f[i-1]+0*f[i+0]+5*f[i+1]-4*f[i+2]+1*f[i+3])#/(2*1.0*h**5)
        df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])#/(8*1.0*h**3)

        return df3_xi[0], df5_xi[0], df7_xi[0]

    def compute_differentials_order_246(self, Xi, EpsilonVec, nr_left_points=5):
        '''
        Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
        canonical base (with current_dim=i)
        Note: EpsilonVec's norm is related to the precision between points.
        '''

        assert nr_left_points == 5
        Yi = self.F(Xi)
        f = []
        for i in range(nr_left_points):
            f.append(self.F(Xi-(nr_left_points-i)*EpsilonVec))
        f.append(Yi)
        for i in range(nr_left_points):
            f.append(self.F(Xi+(1+i)*EpsilonVec))

        # Formulas computed using:
        # https://web.media.mit.edu/~crtaylor/calculator.html
        i = nr_left_points
        h = EpsilonVec.norm()
        df6_xi = (13*f[i-5]-190*f[i-4]+1305*f[i-3]-4680*f[i-2]+9690*f[i-1]-12276*f[i+0]+9690*f[i+1]-4680*f[i+2]+1305*f[i+3]-190*f[i+4]+13*f[i+5])/(240*1.0*h**6)
        df4_xi = (-82*f[i-5]+1261*f[i-4]-9738*f[i-3]+52428*f[i-2]-140196*f[i-1]+192654*f[i+0]-140196*f[i+1]+52428*f[i+2]-9738*f[i+3]+1261*f[i+4]-82*f[i+5])/(15120*1.0*h**4) # Best
        df2_xi = (8*f[i-5]-125*f[i-4]+1000*f[i-3]-6000*f[i-2]+42000*f[i-1]-73766*f[i+0]+42000*f[i+1]-6000*f[i+2]+1000*f[i+3]-125*f[i+4]+8*f[i+5])/(25200*1.0*h**2)

        return df2_xi[0], df4_xi[0], df6_xi[0]


    ###
    # Display
    ###

    def plot_points(self, X1, Epsilon, epsilon, nr_points=100):
        '''
        Old and deprecated API.
        To be replaced.
        '''
        assert len(X1) <= 6
        colors = [ 'blue', 'green', 'yellow', 'red', 'orange', 'purple' ]
        # For now we only use 2-ouput models
        X = []
        ratio = (1/(nr_points*epsilon))
        Yi_list = [ ]
        output_dim = self.get_output_dimension()
        for i in range(output_dim):
            Yi_list.append([])

        for i in range(nr_points):
            Xi = X1+ratio*i*Epsilon
            Yi = self.F(Xi)
            X.append(ratio*i*epsilon)
            for k in range(len(Yi)):
                Yi_list[k].append(self.get_coordinate_of_point(Yi,k))

        for k in range(len(Yi_list)):
            plt.scatter(X,Yi_list[k],s=8,color=colors[k])

        plt.show()

    def __compute_curves(self, X1, Epsilon, epsilon, nr_points=100):
        '''
        Computes the X and the Y points to plot.
        '''
        X = []
        ratio = (1/(nr_points*epsilon))
        Yi_list = [ ]
        output_dim = self.get_output_dimension()
        for i in range(output_dim):
            Yi_list.append([])

        for i in range(nr_points):
            Xi = X1+ratio*i*Epsilon
            Yi = self.F(Xi)
            X.append(ratio*i*epsilon)
            for k in range(len(Yi)):
                Yi_list[k].append(self.get_coordinate_of_point(Yi,k))

        return X, Yi_list

    def compute_differentials(self, X1, Epsilon, epsilon, nr_points=100):
        '''
        Computes the X and the Y points to plot.
        '''
        X = []
        P = []
        ratio = (1/(nr_points*epsilon))
        dFi_list1 = [ ]
        dFi_list2 = [ ]
        dFi_list3 = [ ]
        dFi_list4 = [ ]
        dFi_list5 = [ ]
        dFi_list6 = [ ]
        dFi_list7 = [ ]
        output_dim = self.get_output_dimension()
        for i in range(output_dim):
            dFi_list1.append([])
            dFi_list2.append([])
            dFi_list3.append([])
            dFi_list4.append([])
            dFi_list5.append([])
            dFi_list6.append([])
            dFi_list7.append([])

        norm_adj_points = ratio*Epsilon.norm()

        for i in range(nr_points):
            P.append(X1+ratio*(i)*Epsilon)
            X.append(ratio*(i)*epsilon)
            for k in range(output_dim):
                if i > 1:
                    Yim0 = self.F(P[-3])
                    Yim2 = self.F(P[-1])
                    V0 = (Yim2-Yim0) / (2*norm_adj_points)
                    dFi_list1[k].append(self.get_coordinate_of_point(V0,k))

                if i > 3:
                    V0 = dFi_list1[k][-3]
                    V2 = dFi_list1[k][-1]
                    A0 = (V2-V0) / (2*norm_adj_points)
                    dFi_list2[k].append(A0)

                if i > 5:
                    A0 = dFi_list2[k][-3]
                    A2 = dFi_list2[k][-1]
                    H0 = (A2-A0) / (2*norm_adj_points)
                    dFi_list3[k].append(H0)

                if i > 7:
                    H0 = dFi_list3[k][-3]
                    H2 = dFi_list3[k][-1]
                    J0 = (H2-H0) / (2*norm_adj_points)
                    dFi_list4[k].append(J0)

                if i > 9:
                    J0 = dFi_list4[k][-3]
                    J2 = dFi_list4[k][-1]
                    K0 = (J2-J0) / (2*norm_adj_points)
                    dFi_list5[k].append(K0)

                if i > 11:
                    K0 = dFi_list5[k][-3]
                    K2 = dFi_list5[k][-1]
                    W0 = (K2-K0) / (2*norm_adj_points)
                    dFi_list6[k].append(W0)

                if i > 13:
                    W0 = dFi_list6[k][-3]
                    W2 = dFi_list6[k][-1]
                    WW0 = (W2-W0) / (2*norm_adj_points)
                    dFi_list7[k].append(WW0)

        return X, dFi_list1, dFi_list2, dFi_list3, dFi_list4, dFi_list5, dFi_list6, dFi_list7

    def plot_curves(self, X1, Epsilon, epsilon, nr_points=100, plot_df3=True, plot_df4=True, plot_df5=True, plot_df6=True, plot_df7=False, display_df1=False, with_fft=False, display_curves=True, index=0, prefix='graph', dpi=1200):

        Xi0, Yi_list = self.__compute_curves(X1, Epsilon, epsilon, nr_points=nr_points)
        Xi, dFi1_list, dFi2_list, dFi3_list, dFi4_list, dFi5_list, dFi6_list, dFi7_list = self.compute_differentials(X1, Epsilon, epsilon, nr_points=nr_points)

        Xi1 = Xi[1:][:-1]
        Xi2 = Xi[2:][:-2]
        Xi3 = Xi[3:][:-3]
        Xi4 = Xi[4:][:-4]
        Xi5 = Xi[5:][:-5]
        Xi6 = Xi[6:][:-6]
        Xi7 = Xi[7:][:-7]

        zeros = [ 0 for i in range(len(Xi0)) ]
        assert len(dFi1_list) == len(Yi_list)
        assert len(dFi2_list) == len(Yi_list)

        fig, axes = plt.subplots(len(Yi_list),2)
        fig.suptitle('Display path from X1 to X2 with F, dF1, dF2')
        for k in range(len(Yi_list)):
            Legends = []
            if len(Yi_list) >= 2:
                current_axe = axes[k][0]
            else:
                current_axe = axes[0]
            current_axe.plot(Xi0, Yi_list[k], color='b')
            Legends += [ "Y=$F(X)$" ]
            current_axe.plot(Xi1, dFi1_list[k], color='yellow')
            Legends += [ "Y=$F^{(1)}(X)$" ]
            current_axe.plot(Xi2, dFi2_list[k], color='orange')
            Legends += [ "Y=$F^{(2)}(X)$" ]
            current_axe.plot(Xi0, zeros, color='grey', linestyle='dashed')
            Legends += [ "Y=0" ]
            current_axe.legend(Legends)

        for k in range(len(Yi_list)):
            Legends = []
            if len(Yi_list) >= 2:
                current_axe = axes[k][1]
            else:
                current_axe = axes[1]
            if with_fft:
                y1b = np.fft.fft(dFi1_list[k])
                current_axe.plot(Xi1, y1b, color='yellow')
            else:
                current_axe.plot(Xi1, dFi1_list[k], color='yellow')
            Legends += [ "Y=$F^{(1)}(X)$" ]
            if with_fft:
                y2b = np.fft.fft(dFi2_list[k])
                current_axe.plot(Xi2, y2b, color='orange')
            else:
                current_axe.plot(Xi2, dFi2_list[k], color='orange')
            Legends += [ "Y=$F^{(2)}(X)$" ]
            if not with_fft:
                current_axe.plot(Xi0, zeros, color='grey', linestyle='dashed')
                Legends += [ "Y=0" ]
            if plot_df3:
                if with_fft:
                    y3b = np.fft.fft(dFi3_list[k])
                    current_axe.plot(Xi3, y3b, color='pink')
                else:
                    current_axe.plot(Xi3, dFi3_list[k], color='pink')
                Legends += [ "Y=$F^{(3)}(X)$" ]
            if plot_df4:
                if with_fft:
                    y4b = np.fft.fft(dFi4_list[k])
                    current_axe.plot(Xi4, y4b, color='purple')
                else:
                    current_axe.plot(Xi4, dFi4_list[k], color='purple')
                Legends += [ "Y=$F^{(4)}(X)$" ]
            if plot_df5:
                if with_fft:
                    y5b = np.fft.fft(dFi5_list[k])
                    current_axe.plot(Xi5, y5b, color='black')
                else:
                    current_axe.plot(Xi5, dFi5_list[k], color='black')
                Legends += [ "Y=$F^{(5)}(X)$" ]
            if plot_df6:
                if with_fft:
                    y6b = np.fft.fft(dFi6_list[k])
                    current_axe.plot(Xi6, y6b, color='green')
                else:
                    current_axe.plot(Xi6, dFi6_list[k], color='green')
                Legends += [ "Y=$F^{(6)}(X)$" ]
            if plot_df7:
                if with_fft:
                    y7b = np.fft.fft(dFi7_list[k])
                    current_axe.plot(Xi7, y7b, color='brown')
                else:
                    current_axe.plot(Xi7, dFi7_list[k], color='brown')
                Legends += [ "Y=$F^{(7)}(X)$" ]
            current_axe.legend(Legends)

        if display_df1:
            for k in range(len(dFi1_list)):
                print(f"-------------- dF/dx {k}-----------------")
                for i in range(len(dFi1_list[k])):
                    print(f"dF/dx(lambda={Xi1[i]}) = {dFi1_list[k][i]}", )
                print("----------------------------------------------")

        # ~ plt.figure(figsize=(80,60))
        # ~ plt.savefig('%s_%03d_dpi_%d.png' % (prefix, index,dpi))
        if display_curves:
            plt.show()

    def plot_curves2(self, X1, Epsilon, epsilon, nr_points=100, plot_df3=True, plot_df4=True, plot_df5=True, plot_df6=True, plot_df7=False, display_df1=False, with_fft=False, display_curves=True, index=0, prefix='graph', dpi=1200):

        Xi0, Yi_list = self.__compute_curves(X1, Epsilon, epsilon, nr_points=nr_points)

        Xi, dFi1_list, dFi2_list, dFi3_list, dFi4_list, dFi5_list, dFi6_list, dFi7_list = self.compute_differentials(X1, Epsilon, epsilon, nr_points=nr_points)

        Xi1 = Xi[1:][:-1]
        Xi2 = Xi[2:][:-2]
        # ~ Xi3 = Xi[3:][:-3]
        Xi4 = Xi[4:][:-4]
        # ~ Xi5 = Xi[5:][:-5]
        # ~ Xi6 = Xi[6:][:-6]
        # ~ Xi7 = Xi[7:][:-7]

        g12 = []
        g13 = []
        g23 = []
        g24 = []
        for i in range(len(Xi4)):
            g12.append(dFi2_list[0][1:][:-1][i] / dFi1_list[0][2:][:-2][i])
            g13.append(dFi3_list[0][i] / dFi1_list[0][2:][:-2][i])
            g23.append(dFi3_list[0][i] / dFi2_list[0][1:][:-1][i])
            g24.append(dFi4_list[0][i] / dFi2_list[0][1:][:-1][i])

        zeros = [ 0 for i in range(len(Xi0)) ]
        assert len(dFi1_list) == len(Yi_list)
        assert len(dFi2_list) == len(Yi_list)

        fig, axes = plt.subplots(len(Yi_list), 2)
        fig.suptitle('Display path from X1 to X2 with F, dF1, dF2')
        for k in range(len(Yi_list)):
            Legends = []
            if len(Yi_list) >= 2:
                current_axe = axes[0][k]
            else:
                current_axe = axes[0]
            current_axe.plot(Xi0, Yi_list[k], color='b')
            Legends += [ "Y=$F(X)$" ]
            current_axe.plot(Xi1, dFi1_list[k], color='yellow')
            Legends += [ "Y=$F^{(1)}(X)$" ]
            current_axe.plot(Xi2, dFi2_list[k], color='orange')
            Legends += [ "Y=$F^{(2)}(X)$" ]
            current_axe.plot(Xi0, zeros, color='grey', linestyle='dashed')
            Legends += [ "Y=0" ]
            current_axe.legend(Legends)

        for k in range(len(Yi_list)):
            Legends = []
            if len(Yi_list) >= 2:
                current_axe = axes[1][k]
            else:
                current_axe = axes[1]

            current_axe.plot(Xi0, zeros, color='grey', linestyle='dashed')
            Legends += [ "Y=0" ]
            current_axe.plot(Xi4, g12, color='yellow')
            Legends += [ "G12" ]
            current_axe.plot(Xi4, g13, color='orange')
            Legends += [ "G13" ]
            current_axe.plot(Xi4, g23, color='pink')
            Legends += [ "G23" ]
            current_axe.plot(Xi4, g24, color='purple')
            Legends += [ "G24" ]
            current_axe.legend(Legends)

        if display_df1:
            for k in range(len(dFi1_list)):
                print(f"-------------- dF/dx {k}-----------------")
                for i in range(len(dFi1_list[k])):
                    print(f"dF/dx(lambda={Xi1[i]}) = {dFi1_list[k][i]}", )
                print("----------------------------------------------")

        if display_curves:
            plt.show()
        else:
            # ~ plt.figure(figsize=(80,60))
            plt.savefig('%s_%03d_dpi_%d.png' % (prefix, index,dpi))

    ###
    # DNN
    ###

    def is_contractive(self, strictly=False):
        """
        Returns True if the network is contractive, False otherwise.
        In this case (for now maybe?) we considere only the first layer.
        Note: This may need to be expanded to the other layers as well.
        """
        input_dim_layer0 = self.get_input_dimension()
        output_dim_layer0 = self.get_nr_neurons(0)
        if strictly:
            if input_dim_layer0 > output_dim_layer0:
                return True
        else:
            if input_dim_layer0 >= output_dim_layer0:
                return True
        return False

    def create_static_instance(self, instance=1):
        '''
        Return a static instance of an (already trained) DNN.
        '''
        if instance in self.dnn_instances_loaders.keys():
            self.instance = instance
            f = self.dnn_instances_loaders[instance]
            return f()
        else:
            raise RuntimeError("[!] Unimplemented static DNN!")

    ###
    # Points
    ###

    def get_coordinate_of_point(self, P, i):
        return P[i]

    def get_Ei(self, i, N):
        '''
        Returns unitary vector.
        '''
        assert i >= 0 and i < N
        L = [ 0.0 ] * N
        L[i] = 1
        return self.point_from_list(L)

    def point_from_list(self):
        raise RuntimeError("[!] Unimplemented static DNN!")

    def get_random_point(self, input_dim=2, B=100):
        '''
        Return a random point P, element of R^dim.
        '''
        # ~ bound = np.random.random_sample((1,))
        # ~ if bound < 0.5:
            # ~ bound = -B * np.random.random_sample((1,))
        # ~ else:
            # ~ bound = B * np.random.random_sample((1,))

        v = np.random.uniform(-B, B, size=(1, input_dim))
        # ~ L = list(bound * np.random.random_sample((input_dim,)))
        return self.point_from_list(v[0])

    def create_point(self, L):
        '''
        Returns a point object created from a list.
        '''
        return self.point_from_list(L)

    def check_linearity(self, X0, X1):
        '''
        Checks if the two points belong to a linear zone.
        '''

        if self.is_HP:
            sensitivity=1e-27
        else:
            sensitivity=1e-15

        Y0 = self.F(X0)
        Y1 = self.F(X0 + X1)
        Y2 = self.F(X0 - X1)
        q = (Y1+Y2)[0]/Y0[0]
        if np.isclose(q, 2.0, atol=sensitivity):
            return True
        else:
            return False

    def dot_product(self, X, Y):
        '''
        Computes the dot product between 2 elements.
        Note: Needs to be replaced with faster primitives. (TODO)
        '''
        p = 0
        assert len(X) == len(Y)
        for i in range(len(X)):
            p += X[i]*Y[i]
        return p

    ###
    # Gradients
    ###

    def adaptive_gradient_descent(self, Xi, epsilon=1e-7, verbose=False):
        '''
        Descente de gradient (adaptative)
        https://dmitrijskass.netlify.app/2021/04/15/adagrad-adaptive-gradient-algorithm/
        '''
        input_dimension = self.get_input_dimension()
        Gi = self.point_from_list([0.0]*input_dimension)
        for i in range(10):
            Yi = self.F(Xi)
            dfdxi = []
            for j in range(input_dimension):
                Xi_ip = Xi+(epsilon)*self.get_Ei(j,input_dimension)
                Yi_ip = self.F(Xi_ip)
                if verbose:
                    print(f"\t dF/dx{j}: {((Yi_ip-Yi)/(epsilon))[0]}")
                dfdxi.append(((Yi_ip-Yi)/(epsilon))[0])

            gi = self.point_from_list(dfdxi)
            for i in range(input_dimension):
                Gi[i] += gi[i]**2
                step = (1 / np.sqrt(Gi[i] + 1e-12)) * gi[i]
                Xi[i] = Xi[i] - step

            dfdx = sum([ Xi[i]*dfdxi[i] for i in range(input_dimension) ])
            print(f"[gradient_descent] df/dv {float(dfdx):.15f}")
            if is_equal(dfdx, 0.0, 1e-4):
                break

        return Xi, dfdx

    def gradient_descent(self, Vi, nr_iterations=20, epsilon=1e-7, verbose=False):
        '''
        Descente de gradient (simple)
        '''
        input_dimension = self.get_input_dimension()
        Gi = Vi
        if verbose:
            print(f"[debug] gradient-descent: X0:{Vi}")
        for i in range(nr_iterations):
            Yi = self.F(Gi)
            if verbose:
                print(f"[debug] gradient-descent: iter:{i}, Yi:{Yi}")
            dfdxi = []
            for j in range(input_dimension):
                #Xi_ip = Vi+(epsilon)*self.get_Ei(j,input_dimension)
                Xi_ip = Gi+(epsilon)*self.get_Ei(j,input_dimension)
                Yi_ip = self.F(Xi_ip)
                if verbose:
                    print(f"[debug] gradient-descent: dF/dx{j}:{((Yi_ip-Yi)/(epsilon))[0]}")
                dfdxi.append(((Yi_ip-Yi)/(epsilon))[0])

            gi = self.create_point(dfdxi)
            for i in range(input_dimension):
                Gi[i] += -gi[i]*10

            dfdx = sum([ Gi[i]*dfdxi[i] for i in range(input_dimension) ])
        if verbose:
            print(f"[debug] gradient-descent: Xf:{Gi}")
        return Gi,dfdx

    ###
    # Signatures
    ###

    # Method #1 - correlation
    def find_signature(self, requested_sig, layer_id):
        '''
        Returns the best possible matching signature within layer_id.
        Note: the correlation facture is returned as well the calling API
        can decide to trash or not requested_sig.
        '''
        real_signatures = self.get_signatures(layer_id)
        best_correlation = None
        best_correlation_idx = None

        for i, sig_nij_aff in enumerate(real_signatures):
            sig_nij, _ = sig_nij_aff
            correlation = get_signature_correlation(requested_sig, sig_nij)
            if best_correlation is None:
                best_correlation = correlation
                best_correlation_idx = i
                continue
            elif correlation < best_correlation:
                best_correlation = correlation
                best_correlation_idx = i
                continue
        return best_correlation_idx, real_signatures[best_correlation_idx], best_correlation

    # Method #1 - correlation
    def find_partial_signature(self, requested_sig, layer_id):
        '''
        Returns the best possible matching signature within layer_id.
        Note: the correlation facture is returned as well the calling API
        can decide to trash or not requested_sig.
        '''
        real_signatures = self.get_signatures(layer_id)
        best_correlation = None
        best_correlation_idx = None

        for i, sig_nij_aff in enumerate(real_signatures):
            sig_nij, _ = sig_nij_aff
            correlation = get_signature_correlation(requested_sig, sig_nij)
            if best_correlation is None:
                best_correlation = correlation
                best_correlation_idx = i
                continue
            elif correlation < best_correlation:
                best_correlation = correlation
                best_correlation_idx = i
                continue
        return best_correlation_idx, real_signatures[best_correlation_idx], best_correlation

    # Method #2 - hash table using signatures of vectors.
    def compute_hash(self, signature, proj_mat):
        '''
        Application of:
        https://proceedings.mlr.press/v80/kang18b/kang18b.pdf
        '''
        x = np.asarray(signature)
        proj = proj_mat.dot(x)  # projection aléatoire
        bits = (proj >= 0).astype(np.uint8)   # signe -> 0/1
        signature = 0
        for b in bits:
            signature = (signature << 1) | int(b)
        return signature

    def hamming_distance(self, sig1, sig2):
        """
        Hamming distance between 2 signatures
        """
        x = sig1 ^ sig2  # XOR
        return bin(x).count("1")

    def find_signature2(self, requested_sigs, layer_id, truncation=0):
        '''
        Returns the best possible matching signature within layer_id.
        Note: the correlation facture is returned as well the calling API
        can decide to trash or not requested_sig.
        '''
        real_signatures = self.get_signatures(layer_id)
        real_signatures2 = []
        if truncation and len(real_signatures[0][0]) >= truncation:
            for real_sig in real_signatures:
                real_sig2 = []
                for i in range(truncation):
                    real_sig2.append(real_sig[0][i])
                for i in range(len(real_sig[0])-truncation):
                    real_sig2.append(0)
                real_signatures2.append(real_sig2)
        else:
            for real_sig in real_signatures:
                real_signatures2.append(real_sig[0])

        real_signatures = real_signatures2
        signature_length = len(real_signatures[0])
        projection_matrix = np.random.randn(256, signature_length)
        hashes = {}
        hash_list = []
        for i, sig_nij_aff in enumerate(real_signatures):
            h = self.compute_hash(sig_nij_aff,projection_matrix)
            hashes[h] = sig_nij_aff
            hash_list.append(h)

        results = []
        for i, requested_sig in enumerate(requested_sigs):
            best_distance = None
            best_hash = None
            best_idx = None
            h_candidate = self.compute_hash(requested_sig,projection_matrix)
            for j, h_nij in enumerate(hash_list):
                d_candidate = self.hamming_distance(h_candidate, h_nij)
                if best_distance is None or d_candidate < best_distance:
                    best_distance = d_candidate
                    best_hash = h_nij
                    best_idx = j
                    continue
            results.append([best_idx, hashes[best_hash], best_distance])

        return results


    ###
    # Misc
    ###

    def mu(self,X,Y,lmbda):
        """
        Returns a point between X and Y depending on lmbda.
        """
        if not (lmbda >= 0 and lmbda <= 1):
            return None
        else:
            return self.create_point(list(X+lmbda * (Y-X)))

    ###
    # Attacking API - GeLU/Sigmoid aka NL_ API
    ###

    def compute_affine_parameter_from_single_point(self, Xi, signature):
        '''
        Very simple function to retrieve the affine parameter based on
        the signature if we have located a point of the hyperplan.
        '''

        bj = 0
        for i in range(len(Xi)):
            bj += Xi[i]*signature[i]
        return -bj

    ###
    # Attacking API - ReLU - aka RELU_ API
    ###

    def find_critical_points(self, X1, X2, Epsilon, epsilon, xa, xb, y_idx, verbose=False):
        '''
        Note: This function is not 100% perfect.
        '''

        if verbose:
            print(f"[+] find_critical_points({xa}, {xb})")

        Xa = self.mu(X1, X2, xa)
        Xb = self.mu(X1, X2, xb)
        if (Xa is None) or (Xb is None):
            return []
        X0 = (Xa+Xb)/2
        x0 = (xa+xb)/2 # Also compute the x0 offset

        Ya = self.F(Xa)
        Yb = self.F(Xb)
        Y0 = self.F(X0)

        ya = Ya[y_idx]
        yb = Yb[y_idx]

        Ma = (self.F(Xa+Epsilon) - Ya)[y_idx]
        Mb = (Yb- self.F(Xb-Epsilon))[y_idx]
        ma = Ma / epsilon
        mb = Mb / epsilon

        if is_equal(Y0[y_idx], ((Ya + Yb)/2)[y_idx]): # Worse case we do not find the point, it's better than finding an incorrect point.
            if verbose:
                print(f"\t-> Linear relation detected in [ Xa={xa}, Xb={xb} ], Quitting.") # TODO.
            return []

        if ma == mb:
            # TODO: Theoretically, there could
            # be a special case where this check is
            # not enough. However practically speaking
            # it just means missing a critical point.
            # Let's just continue harvesting instead.
            return [ ]

        x_star = xa + (yb-ya-mb*(xb-xa)) / (ma-mb) ## OK
        X_star = self.mu(X1, X2, x_star)
        if (X_star is None):
            return []
        F1 = self.F(X_star)[y_idx]
        F2 = ya + ma*((yb-ya-mb*(xb-xa)))/(ma-mb)

        if is_equal(F1,F2):
            # If this condition happens to be true
            # then most likely we found a critical case.
            return [ X_star ]
        else:
            return self.find_critical_points(X1, X2, Epsilon, epsilon, xa, x0, y_idx) + self.find_critical_points(X1, X2, Epsilon, epsilon, x0, xb, y_idx)

