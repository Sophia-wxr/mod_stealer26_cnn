#!/usr/bin/env python3

import sys
import numpy as np
from matplotlib import pyplot as plt

sys.path.append(".")
from libDNN import convert_to_float64, get_mat_layer_i
# Configuration & display
from display import cheat_layer0_a0_recovery
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

def get_LMYi(dnn_obj, Xi, current_layer):
    L = []
    M = []
    X0 = Xi
    for layer_idx in range(current_layer):
        nr_neurons_at_li = len(dnn_obj.get_neurons(layer_idx))
        m = []
        for neuron_id in range(nr_neurons_at_li):
            answer, _ = dnn_obj.is_neuron_active_at_Xi2(layer_idx, neuron_id, X0) # TODO.
            m.append(int(answer))
        L += m
        M.append(m)
        X0 = dnn_obj.get_neurons_output(X0, layer_idx, with_nonlinearity=True)
    return X0, M, L

# Construire la matrice du layer.
def get_Mf(dnn_obj, Xi, current_layer, M):
    Mf = np.identity(len(Xi))
    for li in range(current_layer):
        Mi, _, _ = get_mat_layer_i(dnn_obj, li)
        for c in range(len(M[li])):
            if M[li][c] == 0:
                Mi[:,c] = 0
        Mf = np.matmul(Mf, Mi)
    return Mf

# ~ def create_invert_function(dnn_obj, Xi0, current_layer=1):

    # ~ _, M, _ = get_LMYi(dnn_obj, Xi0, current_layer)
    # ~ print("M", M)

    # ~ # CONSTRUCTION DE MF/BF
    # ~ Mf = get_Mf(dnn_obj, Xi0, current_layer, M)

    # ~ def invert_function(Yi, Y0):
        # ~ if list(Yi) == list(Y0):
            # ~ return Xi0
        # ~ Epsilon = Yi-Y0
        # ~ #preimage_Epsilon = np.linalg.pinv(Mf.T, rcond=1e-15) @ (np.array(Epsilon))
        # ~ preimage_Epsilon = scipy.linalg.pinv(Mf.T) @ (np.array(Epsilon))
        # ~ return dnn_obj.create_point(list(np.array(list(Xi0)) + preimage_Epsilon))

    # ~ def rescale_function(EpsilonVec):
        # ~ expected_norm = EpsilonVec.norm()
        # ~ if expected_norm < 1e-5:
            # ~ return EpsilonVec

        # ~ preimage_Epsilon = scipy.linalg.pinv(Mf.T) @ (np.array(EpsilonVec))
        # ~ new_norm = dnn_obj.create_point(list(preimage_Epsilon)).norm()
        # ~ k = expected_norm/new_norm
        # ~ return k*EpsilonVec

    # ~ return 0, Xi0, invert_function, rescale_function

def attack_recover_a0v2(dnn_obj, zones, epsilon, target_layer, target_coef=0):
    """
    Being given a signature and the affine parameter, recover a_0 or a_i in general.
    """

    # hardcoded parameters
    nr_plot_points = 50
    nr_attempts    = 10
    boundary       = 4096
    nr_H_points    = 8

    # Recovering ai (with i=0)
    for ii, zone in enumerate(zones):

        sig = zone.get_hyperplan_signature()
        bij = zone.get_hyperplan_bj()
        H_points = [ dnn_obj.get_random_point_of_hyperplan((sig,bij), boundary) for j in range(nr_H_points) ]

        for jj, X0 in enumerate(H_points):

            Ei0 = dnn_obj.create_point(list(dnn_obj.get_Ei(target_coef,len(X0))))
            EpsilonVec = dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(0, len(X0))))

            def get_couples1(X1, X2, nr_points, EpsilonVec, nr_attempts=20, with_plot=False):

                for i in range(nr_attempts):
                    dFi2_list = []
                    Pi = []
                    for i in range(nr_points+1):
                        Xi = dnn_obj.mu(X1,X2,i*(1/nr_points))
                        # ~ _, Xi0, invert_function, rescale_function = create_invert_function(dnn_obj, Xi, target_layer)
                        invert_function = None
                        _, df2, _, _ = dnn_obj.compute_differentials_order_1234(Xi, EpsilonVec, inverse_function=invert_function)
                        dFi2_list.append(df2)
                        Pi.append(dnn_obj.create_point(list(Xi)))

                    first_sign = None
                    error = None
                    for i, df2_i in enumerate(dFi2_list):
                        if df2_i < 0:
                            current_sign = -1
                        else:
                            current_sign = 1
                        if i == 0:
                            first_sign = current_sign
                            continue
                        if current_sign * first_sign < 0:
                            if cfg.dbg_a0:
                                print(f"[debug] a0_recovery: found an intervalle {i-1} {i}")
                            first_sign = current_sign
                            X1 = Pi[i-1]
                            X2 = Pi[i]
                            error=np.abs(np.abs(dFi2_list[i-1])-np.abs(dFi2_list[i]))
                            break

                if with_plot:
                    plt.plot(range(nr_points+1), dFi2_list, 'go--', linewidth=2, markersize=1)
                    plt.show()

                return X1,X2,error

            X1 = X0 - 15*Ei0
            X2 = X0
            Xa1,Xa2,err1 = get_couples1(X1, X2, nr_plot_points, EpsilonVec, nr_attempts=nr_attempts, with_plot=cfg.dbg_a0)
            if err1 is None:
                print("[debug] attack_recover_a0: attack failed for given Xi, retrying with another one")
                continue

            X2 = X0 + 15*Ei0
            X1 = X0
            Xb1,Xb2,err2 = get_couples1(X1, X2, nr_plot_points, EpsilonVec, nr_attempts=nr_attempts, with_plot=cfg.dbg_a0)
            if err2 is None:
                print("[debug] attack_recover_a0: attack failed for given Xi, retrying with another one")
                continue

            Xa = dnn_obj.create_point(list(0.5*(Xa1+Xa2)))
            Xb = dnn_obj.create_point(list(0.5*(Xb1+Xb2)))

            # ~ _, df20, _, _ = dnn_obj.compute_differentials_order_1234(Xa, EpsilonVec, inverse_function=None)
            # ~ _, df21, _, _ = dnn_obj.compute_differentials_order_1234(Xb, EpsilonVec, inverse_function=None)

            ai = convert_to_float64(1/(Xb[target_coef]-Xa[target_coef])*2*2**(1/2))
            print(f"\t-> a{target_coef}_{ii}: {ai}")
            zone.set_neuron_a0(ai)
            break

    # ~ cheat_a0_recovery(dnn_obj, zones, target_layer)



def attack_recover_layer0_a0(dnn_obj, zones, epsilon, target_layer, target_coef=0):
    """
    Being given a signature and the affine parameter, recover a_0 or a_i in general.
    """

    # hardcoded parameters
    nr_plot_points = 150
    nr_attempts    = 10
    boundary       = 1024
    nr_H_points    = 8

    # Recovering ai (with i=0)
    for ii, zone in enumerate(zones):

        current_sign = 0
        sig = zone.get_neuron_signature()
        bij = zone.get_neuron_bj()
        H_points = [ dnn_obj.get_random_point_of_hyperplan((sig,bij), boundary) for j in range(nr_H_points) ]
        if H_points[0] is None:
            return
        # ~ EpsilonVec = dnn_obj.create_point(100*epsilon*(H_points[1]-H_points[0]))

        E0 = dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(0, len(H_points[0]))))
        # ~ for Xi in H_points[2:]:
            # ~ x0 = Xi[0]
            # ~ r1 = dnn_obj.F(Xi)
            # ~ Xi2 = Xi+EpsilonVec
            # ~ x1 = Xi2[0]
            # ~ r2 = dnn_obj.F(Xi2)
            # ~ print((r2-r1)[0]/(x1-x0))

        for jj, Xi in enumerate(H_points):

            Ei0 = dnn_obj.create_point(list(dnn_obj.get_Ei(target_coef,len(Xi))))
            EpsilonVec = dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(0, len(Xi))))

            def get_couples1(X1, X2, nr_points, EpsilonVec, nr_attempts=20, with_plot=False):

                for i in range(nr_attempts):
                    dFi2_list = []
                    Pi = []
                    for i in range(nr_points+1):
                        Xi = dnn_obj.mu(X1,X2,i*(1/nr_points))
                        df2 = dnn_obj.compute_differential_order_2(Xi, EpsilonVec)
                        dFi2_list.append(df2)
                        Pi.append(dnn_obj.create_point(list(Xi)))

                    first_sign = None
                    error = None
                    for i, df2_i in enumerate(dFi2_list):
                        if df2_i < 0:
                            current_sign = -1
                        else:
                            current_sign = 1
                        if i == 0:
                            first_sign = current_sign
                            continue
                        if current_sign * first_sign < 0:
                            if cfg.dbg_a0:
                                print(f"[debug] attack_recover_layer0_a0: found an intervalle {i-1} {i}")
                            first_sign = current_sign
                            X1 = Pi[i-1]
                            X2 = Pi[i]
                            error=np.abs(np.abs(dFi2_list[i-1])-np.abs(dFi2_list[i]))
                            # ~ print("FIRST_SIGN", first_sign)
                            break

                if with_plot:
                    plt.plot(range(nr_points+1), dFi2_list, 'go--', linewidth=2, markersize=1)
                    plt.show()

                return X1,X2,error,current_sign

            X1 = Xi - 15*Ei0
            X2 = Xi
            Xa1,Xa2,err1,last_sign1 = get_couples1(X1, X2, nr_plot_points, EpsilonVec, nr_attempts=nr_attempts, with_plot=cfg.dbg_a0)
            if err1 is None:
                if cfg.dbg_a0:
                    print("[debug] attack_recover_layer0_a0: attack failed for given Xi, retrying with another one")
                continue

            X2 = Xi + 15*Ei0
            X1 = Xi
            Xb1,Xb2,err2,last_sign2 = get_couples1(X1, X2, nr_plot_points, EpsilonVec, nr_attempts=nr_attempts, with_plot=cfg.dbg_a0)
            if err2 is None:
                if cfg.dbg_a0:
                    print("[debug] attack_recover_layer0_a0: attack failed for given Xi, retrying with another one")
                continue

            if last_sign1 == last_sign2:
                if cfg.dbg_a0:
                    print("[debug] attack_recover_layer0_a0: attack failed for given Xi (sign mismatch), retrying with another one")
                continue

            # ~ print("dF2(Xi)", dnn_obj.compute_differential_order_2(Xi, EpsilonVec))

            # ~ for i in range(2):
                # ~ x0 = X1[0]
                # ~ X1b = X1+(-1)**(i)*E0
                # ~ x1 = X1b[0]
                # ~ r1 = dnn_obj.F(X1)
                # ~ r2 = dnn_obj.F(X1b)
                # ~ print("COEF X1", (r2-r1)[0]/(x1-x0))
            # ~ for i in range(2):
                # ~ x0 = X2[0]
                # ~ X2b = X2+(-1)**(i)*E0
                # ~ x1 = X2b[0]
                # ~ r1 = dnn_obj.F(X2)
                # ~ r2 = dnn_obj.F(X2b)
                # ~ print("COEF X2", (r2-r1)[0]/(x1-x0))

            Xa = dnn_obj.create_point(list(0.5*(Xa1+Xa2)))
            Xb = dnn_obj.create_point(list(0.5*(Xb1+Xb2)))

            ai = convert_to_float64(1/(Xb[target_coef]-Xa[target_coef])*2*2**(1/2))
            # ~ sign = zone.get_neuron_sign() * last_sign1
            # ~ print(Xa)
            # ~ print(Xb)
            print(f"\t-> a{target_coef}_{ii}: {ai}")
            if target_coef == 0:
                zone.set_neuron_a0(ai)
            break

    cheat_layer0_a0_recovery(dnn_obj, zones, target_layer)
