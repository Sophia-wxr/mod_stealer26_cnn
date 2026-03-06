#!/usr/bin/env python3

import sys
import numpy as np
sys.path.append(".")
from libDNN import convert_to_float64

def is_zero(x, zero_threshold=1e-50): # TODO.
    if np.abs(x) < zero_threshold:
        return 1
    else:
        return 0

def vec_sum(A,B):
    assert len(A) == len(B)
    for i in range(len(A)):
        A[i] += B[i]

class LinearZone:

    def __init__(self, dnn_obj, Xi, debug=False):
        self.dnn_obj = dnn_obj
        self.Xis = [ Xi ]
        self.Fi = None
        self.EpsilonVectors = {}
        input_dimension = self.dnn_obj.get_input_dimension()
        self.Ei = [ dnn_obj.create_point(list(dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
        self.debug = debug

    def enable_debug(self):
        self.debug = True

    def disable_debug(self):
        self.debug = False

    def get_original_point(self):
        return self.Xis[0]

    def get_Xi(self):
        idx = np.random.choice(len(self.Xis))
        return self.Xis[idx]

    def get_all_Xi(self):
        return self.Xis

    def add_Xi(self, Xi):
        self.Xis.append(Xi)

    def recover_affine_function(self, epsilon=1e-3):

        input_dimension = self.dnn_obj.get_input_dimension()
        Fi = []

        for i in range(input_dimension):

            epsEi = epsilon*self.dnn_obj.get_Ei(i,input_dimension)
            Xi = self.get_original_point()
            X1 = Xi
            X2 = Xi+epsEi

            if not self.dnn_obj.check_linearity(X1, epsEi):
                if self.debug:
                    print("[debug] lz.recover_affine_function: not a linear zone!")
                return None

            Y1 = self.dnn_obj.F(X1)
            Y2 = self.dnn_obj.F(X2)
            wi = (Y2-Y1)[0]
            Fi.append(convert_to_float64(wi/epsilon))

        return Fi

    def get_Fi(self):
        if self.Fi is None:
            self.Fi = self.recover_affine_function()
            # We should actually check if self.Fi was computed correctly
            # at this point.
            assert self.Fi
        return self.Fi

    def get_vector_at_distance(self, i, epsilon):
        if epsilon in self.EpsilonVectors.keys() and i < len(self.EpsilonVectors[epsilon]):
            return self.EpsilonVectors[epsilon][i]
        else:
            if epsilon not in self.EpsilonVectors.keys():
                self.EpsilonVectors[epsilon] = []

            current_nr_vectors = len(self.EpsilonVectors[epsilon])
            if i < current_nr_vectors:
                return self.EpsilonVectors[epsilon][i]

            self.find_new_vectors(epsilon, nr_new_vectors=(current_nr_vectors-i+1))
            return self.EpsilonVectors[epsilon][i]

    def check_linearity_at_distance(self, Xi, epsilon=1e-3):

        input_dimension = self.dnn_obj.get_input_dimension()
        Eir = self.dnn_obj.create_point([ 0 ] * input_dimension)
        for j in range(input_dimension):
            vec_sum(Eir, self.Ei[j] * np.random.random() * epsilon)

        return self.dnn_obj.check_linearity(Xi, Eir)

    def find_new_vectors(self, epsilon, nr_new_vectors=1):

        if epsilon not in self.EpsilonVectors.keys():
            self.EpsilonVectors[epsilon] = []

        if self.debug:
            print(f"[debug] lz.find_new_vectors: creating {nr_new_vectors} new vectors(s)")
        input_dimension = self.dnn_obj.get_input_dimension()
        requested_length = len(self.EpsilonVectors[epsilon]) + nr_new_vectors
        while len(self.EpsilonVectors[epsilon]) != requested_length:

            Eir = self.dnn_obj.create_point([ 0 ] * input_dimension)
            for j in range(input_dimension):
                vec_sum(Eir, self.Ei[j] * np.random.random() * epsilon)

            Xi = self.get_Xi()
            if self.dnn_obj.check_linearity(Xi, Eir):
                self.EpsilonVectors[epsilon].append(Eir)
            else:
                if self.debug:
                    print("[debug] lz.find_new_vectors: outside of the linear zone.")

        return nr_new_vectors


class LinearZones(dict):

    def __init__(self, dnn_obj, epsilon=1e-3, debug=False):
        super().__init__({})
        self.dnn_obj = dnn_obj
        input_dimension = dnn_obj.get_input_dimension()
        self.epsilon = epsilon
        self.Ei = [ dnn_obj.create_point(list(self.epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
        self.debug = debug
        # Set parameters depending on the backend
        if dnn_obj.is_HP:
            self.zero_threshold = 1e-50
        else:
            self.zero_threshold = 1e-15

    def __setitem__(self, key, value):
        super().__setitem__(key, value)

    def enable_debug(self):
        self.debug = True

    def disable_debug(self):
        self.debug = False

    def display(self):

        print("[+] LinearZones:")
        for key in self.keys():
            lz = self[key]
            print(f"\t-> {key:.12f}: {len(lz.get_all_Xi())} points, Fi: {lz.get_Fi()}")

    def remove(self, linear_zone):
        if self.debug:
            print("[debug] lzs.remove: removing element")
        keys = [k for k, v in self.items() if v == linear_zone]
        for k in keys:
            self.pop(k)

    def check_linearity_at_distance(self, Xi, epsilon=1e-3):

        input_dimension = self.dnn_obj.get_input_dimension()
        Eir = self.dnn_obj.create_point([ 0 ] * input_dimension)
        for j in range(input_dimension):
            vec_sum(Eir, self.Ei[j] * np.random.random() * epsilon)

        return self.dnn_obj.check_linearity(Xi, Eir)

    def append(self, new_pts_in_linear_zones):
        for Xi in new_pts_in_linear_zones:

            r = self.check_linearity_at_distance(Xi, epsilon=self.epsilon)
            if not r:
                if self.debug:
                    print(f"[debug] lzs.append: dropping point, not linear anymore at d={self.epsilon}. (1)")
                continue

            df1_xi, df2_xi = self.dnn_obj.compute_differentials_order_12(Xi, self.Ei[0])
            if not is_zero(df2_xi, zero_threshold=self.zero_threshold):
                if self.debug:
                    print("[debug] lzs.append: dropping point, not within a linear enough zone. (2)")
                continue

            k1 = convert_to_float64(df1_xi)
            # ~ k2 = convert_to_float64(df2_xi)
            if k1 in self.keys():
                lz = self[k1]
                lz.add_Xi(Xi)
                if self.debug:
                    print(f"[debug] lzs.append: this point is within an already known linear zone, adding it. (k1={k1})")
                continue
            else:
                if self.debug:
                    print(f"[debug] lzs.append: creating a new linear zone. (k1={k1})")

            new_zone = LinearZone(self.dnn_obj, Xi, debug=self.debug)
            self.__setitem__(k1, new_zone)

    def get_zones(self):
        return list(self.values())

    def __len__(self):
        return len(self.keys())
