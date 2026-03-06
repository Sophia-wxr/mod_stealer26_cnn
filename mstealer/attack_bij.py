#!/usr/bin/env python3

import sys
import numpy as np
from matplotlib import pyplot as plt
from colorama import Fore

sys.path.append(".")
from libDNN import convert_to_float64
from display import apply_color

sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

###
# Method #1: Specific: attacking odd derivatives.
# Works against at least GeLU, SeLU, SiLU.
###

def attack_recover_bij_method1(dnn_obj, layer0_zones, X1, X2, epsilon, inverse_function=None):
    """
    XXX TODO.
    """

    new_candidates = []
    # ~ candidates = []

    Xi = (X1+X2)/2

    for ii, zone in enumerate(layer0_zones):

        sig = zone.get_signature()

        for coef in [ 0.01, 0.1, 1, 2, 4, 8, 16, 32, 64]: ## TODO

            # ~ print("sig", sig)
            S = dnn_obj.create_point(sig)
            print("S=", S)
            V = dnn_obj.create_point(list(S / S.norm()))
            X1 = Xi - coef*V
            X2 = Xi + coef*V

            if cfg.dbg_bij: ### TODO
                # ~ print("COEF", coef)
                # ~ print("Xi", Xi[0], Xi[1])
                # ~ print("WITNESS", V[0], V[1])
                print("X1", X1)
                print("X2", X2)

            EpsilonVec = dnn_obj.create_point(list(dnn_obj.mu(X1,X2,epsilon)-X1))

            def get_couples(X1, X2, nr_points, EpsilonVec, with_plot=False):

                dFi3_list = []
                dFi5_list = []
                dFi7_list = []
                Pi = []
                for i in range(nr_points+1):
                    Xi = dnn_obj.mu(X1,X2,i*(1/nr_points))
                    df3, df5, df7 = dnn_obj.compute_differentials_order_357(Xi, EpsilonVec)
                    dFi3_list.append(df3)
                    dFi5_list.append(df5)
                    dFi7_list.append(df7)
                    Pi.append(Xi)

                if with_plot:
                    plt.plot(range(nr_points+1), dFi3_list, 'go--', linewidth=2, markersize=1)
                    plt.plot(range(nr_points+1), dFi5_list, 'bo--', linewidth=2, markersize=1)
                    plt.plot(range(nr_points+1), dFi7_list, 'ro--', linewidth=2, markersize=1)
                    plt.show()

                dFi3_couples = []
                dFi5_couples = []
                dFi7_couples = []
                for i in range(len(dFi3_list)-1):
                    if dFi3_list[i] <= 0 and dFi3_list[i+1] >= 0:
                        dFi3_couples.append((i,i+1))
                    elif dFi3_list[i] >= 0 and dFi3_list[i+1] <= 0:
                        dFi3_couples.append((i,i+1))
                    if dFi5_list[i] <= 0 and dFi5_list[i+1] >= 0:
                        dFi5_couples.append((i,i+1))
                    elif dFi5_list[i] >= 0 and dFi5_list[i+1] <= 0:
                        dFi5_couples.append((i,i+1))
                    if dFi7_list[i] <= 0 and dFi7_list[i+1] >= 0:
                        dFi7_couples.append((i,i+1))
                    elif dFi7_list[i] >= 0 and dFi7_list[i+1] <= 0:
                        dFi7_couples.append((i,i+1))

                return Pi, dFi3_couples, dFi5_couples, dFi7_couples

            def get_couples2(X1, X2, nr_points, EpsilonVec, with_plot=False):

                dFi2_list = []
                Pi = []
                for i in range(nr_points+1):
                    Xi = dnn_obj.mu(X1,X2,i*(1/nr_points))
                    df2 = dnn_obj.compute_differential_order_2(Xi, EpsilonVec)
                    dFi2_list.append(df2)
                    Pi.append(Xi)

                if with_plot:
                    plt.plot(range(nr_points+1), dFi2_list, 'go--', linewidth=2, markersize=1)
                    plt.show()

                dFi2_couple = []
                best_candidate = None
                for i in range(len(dFi2_list)):
                    if i == 0:
                        best_idx = 0
                        best_candidate = dFi2_list[0]
                        continue

                    if np.abs(dFi2_list[i]) > np.abs(best_candidate):
                        best_idx = i
                        best_candidate = dFi2_list[i]

                dFi2_couple = [ max(0,best_idx-1), min(best_idx+1,len(dFi2_list)-1) ]
                return Pi, dFi2_couple

            print(f"\t-> Attempting to find b{ii}")

            current_Xi = None
            for iii in range(1):
                Pi, L1, L2, L3 = get_couples(X1, X2, 32, EpsilonVec, with_plot=cfg.dbg_bij)

                print("L1", L1)
                print("L2", L2)
                print("L3", L3)

                for slot in L1:
                    if slot in L2 and slot in L3:
                        current_Xi = [ convert_to_float64(Pi[slot[0]][0]), convert_to_float64(Pi[slot[1]][0]) ]
                        current_bi = convert_to_float64(dnn_obj.compute_affine_parameter_from_single_point(Pi[slot[1]],sig))
                        print(f"\t\t Election #{1+iii}: Xi={current_Xi} with slot {slot}")
                        X1 = Pi[slot[0]]
                        X2 = Pi[slot[1]]
                        break

            if current_Xi is None:
                print("[!] Could not find the bi in this intervalle, get_couples() failed.")
                continue

            if dnn_obj.is_HP:
                nr_additional_iterations = 32 # We stop before
            else:
                nr_additional_iterations = 8

            # For testing (=error calculation), prepare the real_signature.
            _, real_sigi, _ = dnn_obj.find_signature(sig, 0)
            last_Xi = current_Xi
            last_bi = current_bi
            for iii in range(nr_additional_iterations):
                Pi, slot = get_couples2(X1, X2, 64, EpsilonVec, with_plot=(cfg.dbg_bij and iii < 3))
                current_Xi = [ convert_to_float64(Pi[slot[0]][0]), convert_to_float64(Pi[slot[1]][0]) ]
                current_bi = convert_to_float64(dnn_obj.compute_affine_parameter_from_single_point(Pi[slot[1]],sig))
                if current_Xi == last_Xi or current_bi == last_bi:
                    print("CA STAGNE, ON SE CASSE", current_bi)
                    new_candidates.append((Pi[slot[1]], sig, current_bi))
                    break

                print(f"\t\t Election #{2+iii}: Xi={current_Xi} with slot {slot}")
                X1 = Pi[slot[0]]
                X2 = Pi[slot[1]]
                if iii == 31: #last_Xi == current_Xi:
                    new_candidates.append([])

                    # ~ mp_xi_err = mpf(0.0)
                    # ~ for j in range(len(Xi)):
                        # ~ mp_xi_err+= Pi[slot[1]][j]*real_sigi[0][j]
                    # ~ mp_xi_err += real_sigi[1]
                    # ~ print(f"\t-> Xi was found! mp_err={mp_xi_err}")
                    # ~ break
                last_Xi = current_Xi
                last_bi = current_bi

            b_recovered = current_bi #dnn_obj.compute_affine_parameter_from_single_point(Pi[slot[1]],sig)
            new_candidates.append((Pi[slot[1]], sig, b_recovered))
            mp_err = real_sigi[1]-b_recovered
            flot64_err = convert_to_float64(real_sigi[1])-convert_to_float64(b_recovered)
            if np.abs(flot64_err) == 0.0:
                color = Fore.GREEN
            elif np.abs(flot64_err) < 1e-3:
                color = Fore.YELLOW
            else:
                color = Fore.RED
            print(f"\t-> b_{ii} (recovered): {convert_to_float64(b_recovered)}, mp_err={mp_err}, float64_err={apply_color(flot64_err, color)}")

            # ~ candidates.append(b_recovered)

    return new_candidates

###
# Method #2: Generic attacking.
# Works at least against GeLU, more tests to come.
###

def get_linear_function(dnn_obj, epsilon, Xi, inverse_function=None):

    def id_function(x,y):
        return x

    if inverse_function is None:
        inverse_function = id_function

    Fi = []
    input_dimension = dnn_obj.get_input_dimension()
    for i in range(input_dimension):

        epsEi = epsilon*dnn_obj.get_Ei(i,input_dimension)
        X1 = Xi
        X2 = Xi+epsEi

        if not dnn_obj.check_linearity(X1, epsEi):
            print("[!] Not a linear zone!")
            return None, None

        Y1 = dnn_obj.F(inverse_function(X1,X1))
        Y2 = dnn_obj.F(inverse_function(X2,X2))
        wi = (Y2-Y1)[0]
        Fi.append(convert_to_float64(wi/epsilon))

    s = 0.0
    for i in range(len(list(Xi))):
        s += list(Xi)[i]*Fi[i]
    C = dnn_obj.F(Xi)-s

    return Fi, C

def attack_recover_bij_layer0_method2(dnn_obj, target_zone, epsilon, coef=0.1, nr_attempts=256):
    """
    XXX TODO.
    """

    sig = target_zone.get_neuron_signature()

    if cfg.dbg_bij:
        print(f"[debug] recover_bij: current sig is {sig}")

    for X0 in target_zone.get_points():
        if cfg.dbg_bij:
            print(f"[debug] recover_bij: X0: {list(X0)}")
        V = dnn_obj.create_point(list(sig))
        V /= V.norm()

        input_dimension = dnn_obj.get_input_dimension()
        Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in [0,1] ]

        M1 = None
        M2 = None

        for i in range(nr_attempts):

            Xi = X0 - coef*i*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=None) # TODO: degager la derivee 4eme
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1], inverse_function=None) # TODO: degager la derivee 4eme

            if df3_x0 == 0 or df2_x0 == 0:
                M1, B1 = get_linear_function(dnn_obj, epsilon, Xi)
                if cfg.dbg_bij:
                    print(f"[debug] recover_bij: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] F1: M={M1} B={B1}")
                if not M1:
                    continue
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M1, B1 = get_linear_function(dnn_obj, epsilon, Xi)
                if cfg.dbg_bij:
                    print(f"[debug] recover_bij: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] F1: M={M1} B={B1}")
                if not M1:
                    continue
                break

        if M1 is None:
            continue

        for i in range(nr_attempts):

            Xi = X0 + i*coef*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=None) # TODO: degager la derivee 4eme
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1], inverse_function=None) # TODO: degager la derivee 4eme

            if df3_x0 == 0 or df2_x0 == 0:
                M2, B2 = get_linear_function(dnn_obj, epsilon, Xi)
                if cfg.dbg_bij:
                    print(f"[debug] recover_bij: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] F2: M={M2} B={B2}")
                if not M2:
                    continue
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M2, B2 = get_linear_function(dnn_obj, epsilon, Xi)
                if cfg.dbg_bij:
                    print(f"[debug] recover_bij: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] F2: M={M2} B={B2}")
                if not M2:
                    continue
                break

        if M2 is None:
            continue

        if (M2[0]-M1[0]) == 0:
            if cfg.dbg_bij:
                print("[debug] Divide by 0 avoided.")
            continue

        # Now we need to add a very important check.
        # We first compute the signature.
        new_signature = [ 1 ]
        for i in range(1,input_dimension):
            ai = convert_to_float64((M2[i]-M1[i]) / (M2[0]-M1[0]))
            new_signature.append(ai)

        # We now need to check that this signature is consistent.
        count = 0
        for i in range(input_dimension):
            if np.abs(new_signature[i]-sig[i]) < 1e-4:
                count += 1
        if cfg.dbg_bij:
            print(f"[debug] Uncovered {new_signature}")
        if count != input_dimension:
            if cfg.dbg_bij:
                print("[debug] Mismatching F1/F2, dropping this candidate.")
            continue

        r = (B2-B1)/(M2[0]-M1[0])
        res = convert_to_float64(r[0])
        return res

    return None
