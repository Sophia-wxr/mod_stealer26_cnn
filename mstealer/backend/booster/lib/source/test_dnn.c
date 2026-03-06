#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "dnn.h"

void test0()
{
    DNN_T *dnn31 = NULL;
    gsl_vector *y1, *y2;
    int i;
    
    double expected_y1[7] = {
        -1.26943366755606,
         1.67295467845489,
         0.506004411380929,
         1.23071835086624,
         1.06702340510246,
        -0.857075237367587,
         1.81470748253635
    };

    double expected_y2[7] = {
        -0.129890657309492,
         1.59389619903626,
         0.350933127066995,
         1.09608644954311,
         0.914284029570401,
        -0.167833671299378,
         1.75152894250158
    };

    printf("--------- TEST0 -------------\n");

    dnn31 = DNN_create_instance31();
    assert(dnn31);

    //~ sage: M0.T*vector([1,0,0,1,1,1]) + B0
    //~ (-1.26943366755606, 1.67295467845489, 0.506004411380929, 1.23071835086624, 1.06702340510246, -0.857075237367587, 1.81470748253635)

    gsl_vector *x = gsl_vector_alloc(6);
    gsl_vector_set(x, 0, 1);
    gsl_vector_set(x, 1, 0);
    gsl_vector_set(x, 2, 0);
    gsl_vector_set(x, 3, 1);
    gsl_vector_set(x, 4, 1);
    gsl_vector_set(x, 5, 1);

    y1 = gsl_vector_alloc(LAYER_get_output_size(dnn31->layers[0]));
    y2 = gsl_vector_alloc(LAYER_get_output_size(dnn31->layers[0]));

    LAYER_apply_affine(dnn31->layers[0], y1, x);
    for(i=0; i<7; i++){
        printf("err_%d: %lf ", i, (gsl_vector_get(y1, i)-expected_y1[i]));
    }
    printf("\n");

    LAYER_apply_fa(dnn31->layers[0], y2, y1);
    for(i=0; i<7; i++){
        printf("err_%d: %lf ", i, (gsl_vector_get(y2, i)-expected_y2[i]));
    }
    printf("\n");

    //~ sage: list(map(lambda x: gelu2(x).n(), M0.T*vector([1,0,0,1,1,1]) + B0))
    //~ [-0.129890657309492,
    //~ 1.59389619903626,
    //~ 0.350933127066995,
    //~ 1.09608644954311,
    //~ 0.914284029570401,
    //~ -0.167833671299378,
    //~ 1.75152894250158]

    gsl_vector_free(x);
    gsl_vector_free(y1);
    gsl_vector_free(y2);

    DNN_delete(dnn31);
}

void test1(void)
{
    /*
     * def gelu2(x): return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * math.pow(x, 3))))
     * 
     * sage: gelu2(1.1234435).n()
     * 0.976500732900078
     * sage: gelu2(2).n()
     * 1.95459769408777
     */

    printf("--------- TEST1 -------------\n");
    printf("gelu_v1(%f) = %.*e (delta=%.*e)\n", 2.0, DECIMAL_DIG, gelu_v1(2.0), DECIMAL_DIG, gelu_v1(2.0)-1.95459769408777);
    printf("gelu_v1(%f) = %.*e (delta=%.*e)\n", 1.1234435, DECIMAL_DIG, gelu_v1(1.1234435), DECIMAL_DIG, gelu_v1(1.1234435)-0.976500732900078);
}

void test2()
{
    DNN_T *dnn31 = DNN_create_instance31();
    gsl_vector *X1 = DNN_get_random_point(dnn31);
    gsl_vector *X2 = DNN_get_random_point(dnn31);
    gsl_vector *y;

    printf("--------- TEST2 -------------\n");
    DISPLAY_vector(X1, "x1 = ");
    y = gsl_vector_alloc(DNN_get_output_dimension(dnn31));
    DNN_F(dnn31, y, X1, 1);
    DISPLAY_vector(y, "y = ");
    gsl_vector_free(y);

    DISPLAY_vector(X2, "x2 = ");
    y = gsl_vector_alloc(DNN_get_output_dimension(dnn31));
    DNN_F(dnn31, y, X2, 1);
    DISPLAY_vector(y, "y = ");
    gsl_vector_free(y);

    DNN_delete(dnn31);
    gsl_vector_free(X1);
    gsl_vector_free(X2);
}

void test3()
{
    DNN_T *dnn = NULL;
    int instance;
    int nr_attempts = 2500;
    int input_dimension;
    double *candidates = NULL;
    int nr_neurons = 0;
    double epsilon = 0.1;
    int truncation;
    unsigned long i,j,k,l;
    char *af = "selu";

    printf("--------- TEST3 (optimal bound) -------------\n");

    int small_networks[4] = { 22, 23, 24, 31 };
    int big_networks[2] = { 50, 51 };
    int boundaries[12] = { 4, 16, 64, 128, 256, 512, 1024, 4096, 8192, 16384, 32768, 65536 };
    int seeds[4] = {0, 42, 1337, 9999 };
    double alphas[2] = {1e-2, 1e-3};

    for(i=0; i<sizeof(small_networks)/sizeof(small_networks[0]); i++) {
        instance = small_networks[i];
        dnn = DNN_create_instance(instance);
        DNN_set_activation_function(dnn, 0, af);
        input_dimension = DNN_get_input_dimension(dnn);
        candidates = malloc(nr_attempts * (input_dimension*sizeof(double)*2));
        assert(candidates);
        truncation = 0;
        for(j=0; j<sizeof(boundaries)/sizeof(boundaries[0]); j++) {
            for(l=0; l<sizeof(alphas)/sizeof(alphas[0]); l++) {
                for(k=0; k<sizeof(seeds)/sizeof(seeds[0]); k++) {
                    nr_neurons = 0;
                    DNN_siever_run_wrapper(dnn, nr_attempts, boundaries[j], epsilon, alphas[l], seeds[k], 0, truncation, candidates, &nr_neurons, 0);
                    printf("network:%d, samples:%d, alpha:%.2e, seed:%d, boundary:%d, truncation:0, nr_neurons:%d\n", instance, nr_attempts, alphas[l], seeds[k], boundaries[j], nr_neurons);
                }
            }
        }
        free(candidates);
    }

    nr_attempts = 1500;
    for(i=0; i<sizeof(big_networks)/sizeof(big_networks[0]); i++) {
        instance = big_networks[i];
        dnn = DNN_create_instance(instance);
        DNN_set_activation_function(dnn, 0, af);
        input_dimension = DNN_get_input_dimension(dnn);
        candidates = malloc(nr_attempts * (input_dimension*sizeof(double)*2));
        assert(candidates);
        truncation = 0;
        for(j=0; j<sizeof(boundaries)/sizeof(boundaries[0]); j++) {
            for(l=0; l<sizeof(alphas)/sizeof(alphas[0]); l++) {
                for(k=0; k<2; k++) { // k=2 is enough at this point.
                    nr_neurons = 0;
                    DNN_siever_run_wrapper(dnn, nr_attempts, boundaries[j], epsilon, alphas[l], seeds[k], 0, truncation, candidates, &nr_neurons, 0);
                    printf("network:%d, samples:%d, alpha:%.2e, seed:%d, boundary:%d, truncation:0, nr_neurons:%d\n", instance, nr_attempts, alphas[l], seeds[k], boundaries[j], nr_neurons);
                }
            }
        }
        free(candidates);
    }
}

void test4()
{
    int i, j, ret;
    DNN_T *dnn = DNN_create_instance(22);
    int input_dimension = DNN_get_input_dimension(dnn);
    double *new_signature = malloc(input_dimension*sizeof(double));
    double new_bj = 0;
    int radius = 1;
    double coef = 0.1;
    int max_distance = 256;

    double s1[4] = {1.0, 1.836723562469341, -1.496078210015192, -1.2497227802501003};
    double s2[4] = {1.0, 5.229364193546327, -2.456802245827617, -0.8463221331036398};
    double s3[4] = {1.0, -0.008241195015151415, -1.4722681034636527, 0.9734488358933071};
    double s4[4] = {1, 0.2674136311990941, -1.4758306412880593, 0.6412975455658321};
    double s5[5] = {1.0, 0.9471020871661068, -1.2441497782313375, -1.355438655008214};

    double *points = NULL;
    int nr_points = 0;

    double *old_signatures[] = {s1, s2, s3, s4, s5};
    for(i=0; i<5; i++) {
        double *old_signature = old_signatures[i];
        printf("----------------\n");
        ret = DNN_fast_lza_wrapper(dnn, 0.1, radius, coef, max_distance, points, nr_points, old_signature, new_signature, &new_bj, 1337, 0, 0);
        if(ret < 0) {
            printf("Failed for this time...\n");
            continue;
        }
        printf("Output.mij: ");
        for(j=0; j<input_dimension; j++) {
            printf("%.15f ", new_signature[j]);
        }
        printf("\n");
        printf("Output.bij: %.15f\n", new_bj);
    }
}

int main(int argc, char **argv)
{
    //~ test0();
    //~ test1();
    //~ test2();
    test3();
    //~ test4();
}
