#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <assert.h>
#include <gsl/gsl_spmatrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_randist.h>
#include <sys/param.h>

#include "dnn.h"
#include "instance1.c"
#include "instance22.c"
#include "instance23.c"
#include "instance24.c"
#include "instance25.c"
#include "instance26.c"
#include "instance27.c"
#include "instance30.c"
#include "instance31.c"
#include "instance50.c"
#include "instance51.c"
#include "instance52.c"
#include "instance60.c"
#include "instance61.c"
#include "instance62.c"

LAYER_T *LAYER_create(void *Mi, void *Bi, int nr_rows, int nr_cols, double (*f)(double x))
{
    LAYER_T *layer = NULL;
    // https://stackoverflow.com/questions/14808908/pointer-to-2d-arrays-in-c
    double (*p_Mi)[nr_rows][nr_cols] = Mi;
    double (*p_Bi)[nr_rows] = Bi;
    int c,r;

    assert(Mi);
    assert(Bi);
    assert(f);

    layer = malloc(sizeof(LAYER_T));
    if(!layer)
        return NULL;

    memset(layer, 0, sizeof(*layer));
    layer->Mi = gsl_matrix_alloc(nr_cols, nr_rows); // Transposed version
    if(!layer->Mi) {
        free(layer);
        return NULL;
    }

    layer->Bi = gsl_vector_alloc(nr_cols);
    if(!layer->Bi) {
        gsl_matrix_free(layer->Mi);
        free(layer);
        return NULL;
    }

    // Mi
    for(r=0; r<nr_rows; r++) {
        for(c=0; c<nr_cols; c++) {
            gsl_matrix_set(layer->Mi, c, r, (*p_Mi)[r][c]);
        }
    }

    // Bi
    for(c=0; c<nr_cols; c++) {
        gsl_vector_set(layer->Bi, c, (*p_Bi)[c]);
    }

    layer->f = f;

    // tmp variables
    layer->y_aff = gsl_vector_alloc(LAYER_get_output_size(layer));
    layer->y_fa = gsl_vector_alloc(LAYER_get_output_size(layer));
    return layer;
}

void LAYER_delete(LAYER_T *layer)
{
    if(!layer)
        return;
    if(layer->Mi)
        gsl_matrix_free(layer->Mi);
    if(layer->Bi)
        gsl_vector_free(layer->Bi);
    layer->f = NULL;
    free(layer);
}

gsl_vector *DNN_get_random_point(DNN_T *dnn)
{
    int B = 100;
    int input_dim = DNN_get_input_dimension(dnn);

    double bound = get_random_double();
    bound = B * get_random_double();
    if(bound < 0.5) {
        bound = -bound;
    }
    return get_random_vector(input_dim, bound);
}

gsl_vector *DNN_get_random_point2(DNN_T *dnn, double boundary)
{
    int input_dim = DNN_get_input_dimension(dnn);
    return get_random_vector(input_dim, boundary);
}

void DNN_set_activation_function(DNN_T *dnn, int layer_idx, char *activation_function)
{
    if(!dnn || !activation_function) {
        printf("[BUG] backend.set_activation_function(): incorrect parameters.\n");
        return;
    }

    if(layer_idx < 0 || layer_idx >= dnn->nr_layers) {
        printf("[BUG] backend.set_activation_function(): incorrect layer selected (%d).\n", layer_idx);
        return;
    }

#if 0
    printf("backend.set_activation_function(): requesting %s for %d\n", activation_function, layer_idx);
#endif

    if(!strcmp(activation_function, "relu")) {
        dnn->layers[layer_idx]->f = relu;
        return;
    }

    if(!strcmp(activation_function, "gelu")) {
        dnn->layers[layer_idx]->f = gelu_v1;
        return;
    }

    if(!strcmp(activation_function, "sigmoid")) {
        dnn->layers[layer_idx]->f = sigmoid;
        return;
    }

    if(!strcmp(activation_function, "linear")) {
        dnn->layers[layer_idx]->f = none;
        return;
    }

    if(!strcmp(activation_function, "none")) {
        dnn->layers[layer_idx]->f = none;
        return;
    }

    if(!strcmp(activation_function, "silu")) {
        dnn->layers[layer_idx]->f = silu;
        return;
    }

    if(!strcmp(activation_function, "tanh")) {
        dnn->layers[layer_idx]->f = t4nh;
        return;
    }

    if(!strcmp(activation_function, "softsign")) {
        dnn->layers[layer_idx]->f = softsign;
        return;
    }

    if(!strcmp(activation_function, "softplus")) {
        dnn->layers[layer_idx]->f = softplus;
        return;
    }

    if(!strcmp(activation_function, "mish")) {
        dnn->layers[layer_idx]->f = mish;
        return;
    }

    if(!strcmp(activation_function, "selu")) {
        dnn->layers[layer_idx]->f = selu;
        return;
    }

    if(!strcmp(activation_function, "elu")) {
        dnn->layers[layer_idx]->f = elu;
        return;
    }

    return;
}

DNN_T *DNN_create_instance(int instance)
{
    if(instance == 1)
        return DNN_create_instance1();

    else if(instance == 22)
        return DNN_create_instance22();

    else if(instance == 23)
        return DNN_create_instance23();

    else if(instance == 24)
        return DNN_create_instance24();

    else if(instance == 25)
        return DNN_create_instance25();

    else if(instance == 26)
        return DNN_create_instance26();

    else if(instance == 27)
        return DNN_create_instance27();

    else if(instance == 30)
        return DNN_create_instance30();

    else if(instance == 31)
        return DNN_create_instance31();

    else if(instance == 50)
        return DNN_create_instance50();

    else if(instance == 51)
        return DNN_create_instance51();

    else if(instance == 52)
        return DNN_create_instance52();

    else if(instance == 60)
        return DNN_create_instance60();

    else if(instance == 61)
        return DNN_create_instance61();

    else if(instance == 62)
        return DNN_create_instance62();

    else {
        printf("[!] Unknown instance %d\n", instance);
        return NULL;
    }
}

void DNN_allocate_temp_variables(DNN_T *dnn)
{
    // global variables
    dnn->x = gsl_vector_alloc(DNN_get_input_dimension(dnn));
    dnn->y = gsl_vector_alloc(DNN_get_output_dimension(dnn));
    dnn->Ei = malloc(sizeof(gsl_vector *)*DNN_get_input_dimension(dnn));
    assert(dnn->Ei);
    for(int i=0; i<DNN_get_input_dimension(dnn); i++) {
        dnn->Ei[i] = gsl_vector_alloc(DNN_get_input_dimension(dnn));
        assert(dnn->Ei[i]);
        gsl_vector_set_zero(dnn->Ei[i]);
        gsl_vector_set(dnn->Ei[i], i, 1);
    }

    // Specific to Order123
    DNN_prepare_differentials_order123(dnn);
}

DNN_T *DNN_create_instance1()
{
    DNN_T *dnn1 = NULL;
    dnn1 = malloc(sizeof(DNN_T));
    if(!dnn1) {
        fprintf(stderr, "[!] DNN_create_instance1() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn1->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn1->layers[0] = LAYER_create(&M0c, &B0c, GET_NR_ROWS(M0c), GET_NR_COLS(M0c), relu);
    dnn1->layers[1] = LAYER_create(&M1c, &B1c, GET_NR_ROWS(M1c), GET_NR_COLS(M1c), none);
    dnn1->nr_layers = 2;
    DNN_allocate_temp_variables(dnn1);
    return dnn1;
}

DNN_T *DNN_create_instance22()
{
    DNN_T *dnn22 = NULL;
    dnn22 = malloc(sizeof(DNN_T));
    if(!dnn22) {
        fprintf(stderr, "[!] DNN_create_instance22() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn22->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn22->layers[0] = LAYER_create(&M0g, &B0g, GET_NR_ROWS(M0g), GET_NR_COLS(M0g), gelu_v1);
    dnn22->layers[1] = LAYER_create(&M1g, &B1g, GET_NR_ROWS(M1g), GET_NR_COLS(M1g), gelu_v1);
    dnn22->layers[2] = LAYER_create(&M2g, &B2g, GET_NR_ROWS(M2g), GET_NR_COLS(M2g), relu);
    dnn22->layers[3] = LAYER_create(&M3g, &B3g, GET_NR_ROWS(M3g), GET_NR_COLS(M3g), relu);
    dnn22->layers[4] = LAYER_create(&M4g, &B4g, GET_NR_ROWS(M4g), GET_NR_COLS(M4g), none);
    dnn22->nr_layers = 5;
    DNN_allocate_temp_variables(dnn22);
    return dnn22;
}

// MEANT FOR TESTING
DNN_T *DNN_create_instance29()
{
    DNN_T *dnn29 = NULL;
    dnn29 = malloc(sizeof(DNN_T));
    if(!dnn29) {
        fprintf(stderr, "[!] DNN_create_instance29() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn29->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    //~ dnn29->layers[0] = LAYER_create(&M0g, &B0g, GET_NR_ROWS(M0g), GET_NR_COLS(M0g), gelu_v1);
    dnn29->layers[1-1] = LAYER_create(&M1g, &B1g, GET_NR_ROWS(M1g), GET_NR_COLS(M1g), gelu_v1);
    dnn29->layers[2-1] = LAYER_create(&M2g, &B2g, GET_NR_ROWS(M2g), GET_NR_COLS(M2g), relu);
    dnn29->layers[3-1] = LAYER_create(&M3g, &B3g, GET_NR_ROWS(M3g), GET_NR_COLS(M3g), relu);
    dnn29->layers[4-1] = LAYER_create(&M4g, &B4g, GET_NR_ROWS(M4g), GET_NR_COLS(M4g), none);
    dnn29->nr_layers = 4;
    DNN_allocate_temp_variables(dnn29);
    return dnn29;
}

DNN_T *DNN_create_instance23()
{
    DNN_T *dnn23 = NULL;
    dnn23 = malloc(sizeof(DNN_T));
    if(!dnn23) {
        fprintf(stderr, "[!] DNN_create_instance23() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn23->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn23->layers[0] = LAYER_create(&M0i, &B0i, GET_NR_ROWS(M0i), GET_NR_COLS(M0i), gelu_v1);
    dnn23->layers[1] = LAYER_create(&M1i, &B1i, GET_NR_ROWS(M1i), GET_NR_COLS(M1i), gelu_v1);
    dnn23->layers[2] = LAYER_create(&M2i, &B2i, GET_NR_ROWS(M2i), GET_NR_COLS(M2i), relu);
    dnn23->layers[3] = LAYER_create(&M3i, &B3i, GET_NR_ROWS(M3i), GET_NR_COLS(M3i), none);
    dnn23->nr_layers = 4;
    DNN_allocate_temp_variables(dnn23);
    return dnn23;
}

DNN_T *DNN_create_instance24()
{
    DNN_T *dnn24 = NULL;
    dnn24 = malloc(sizeof(DNN_T));
    if(!dnn24) {
        fprintf(stderr, "[!] DNN_create_instance24() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn24->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn24->layers[0] = LAYER_create(&M0j, &B0j, GET_NR_ROWS(M0j), GET_NR_COLS(M0j), gelu_v1);
    dnn24->layers[1] = LAYER_create(&M1j, &B1j, GET_NR_ROWS(M1j), GET_NR_COLS(M1j), gelu_v1);
    dnn24->layers[2] = LAYER_create(&M2j, &B2j, GET_NR_ROWS(M2j), GET_NR_COLS(M2j), gelu_v1);
    dnn24->layers[3] = LAYER_create(&M3j, &B3j, GET_NR_ROWS(M3j), GET_NR_COLS(M3j), relu);
    dnn24->layers[4] = LAYER_create(&M4j, &B4j, GET_NR_ROWS(M4j), GET_NR_COLS(M4j), relu);
    dnn24->layers[5] = LAYER_create(&M5j, &B5j, GET_NR_ROWS(M5j), GET_NR_COLS(M5j), none);
    dnn24->nr_layers = 6;
    DNN_allocate_temp_variables(dnn24);
    return dnn24;
}

DNN_T *DNN_create_instance25()
{
    DNN_T *dnn25 = NULL;
    dnn25 = malloc(sizeof(DNN_T));
    if(!dnn25) {
        fprintf(stderr, "[!] DNN_create_instance25() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn25->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn25->layers[0] = LAYER_create(&M0x99, &B0x99, GET_NR_ROWS(M0x99), GET_NR_COLS(M0x99), relu);
    dnn25->layers[1] = LAYER_create(&M1x99, &B1x99, GET_NR_ROWS(M1x99), GET_NR_COLS(M1x99), relu);
    dnn25->layers[2] = LAYER_create(&M2x99, &B2x99, GET_NR_ROWS(M2x99), GET_NR_COLS(M2x99), relu);
    dnn25->layers[3] = LAYER_create(&M3x99, &B3x99, GET_NR_ROWS(M3x99), GET_NR_COLS(M3x99), relu);
    dnn25->layers[4] = LAYER_create(&M4x99, &B4x99, GET_NR_ROWS(M4x99), GET_NR_COLS(M4x99), relu);
    dnn25->layers[5] = LAYER_create(&M5x99, &B5x99, GET_NR_ROWS(M5x99), GET_NR_COLS(M5x99), relu);
    dnn25->layers[6] = LAYER_create(&M6x99, &B6x99, GET_NR_ROWS(M6x99), GET_NR_COLS(M6x99), relu);
    dnn25->layers[7] = LAYER_create(&M7x99, &B7x99, GET_NR_ROWS(M7x99), GET_NR_COLS(M7x99), relu);
    dnn25->layers[8] = LAYER_create(&M8x99, &B8x99, GET_NR_ROWS(M8x99), GET_NR_COLS(M8x99), none);
    dnn25->nr_layers = 9;
    DNN_allocate_temp_variables(dnn25);
    return dnn25;
}

DNN_T *DNN_create_instance26()
{
    DNN_T *dnn26 = NULL;
    dnn26 = malloc(sizeof(DNN_T));
    if(!dnn26) {
        fprintf(stderr, "[!] DNN_create_instance26() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn26->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn26->layers[0] = LAYER_create(&M0xx0, &B0xx0, GET_NR_ROWS(M0xx0), GET_NR_COLS(M0xx0), relu);
    dnn26->layers[1] = LAYER_create(&M1xx0, &B1xx0, GET_NR_ROWS(M1xx0), GET_NR_COLS(M1xx0), relu);
    dnn26->layers[2] = LAYER_create(&M2xx0, &B2xx0, GET_NR_ROWS(M2xx0), GET_NR_COLS(M2xx0), relu);
    dnn26->layers[3] = LAYER_create(&M3xx0, &B3xx0, GET_NR_ROWS(M3xx0), GET_NR_COLS(M3xx0), relu);
    dnn26->layers[4] = LAYER_create(&M4xx0, &B4xx0, GET_NR_ROWS(M4xx0), GET_NR_COLS(M4xx0), relu);
    dnn26->layers[5] = LAYER_create(&M5xx0, &B5xx0, GET_NR_ROWS(M5xx0), GET_NR_COLS(M5xx0), relu);
    dnn26->layers[6] = LAYER_create(&M6xx0, &B6xx0, GET_NR_ROWS(M6xx0), GET_NR_COLS(M6xx0), relu);
    dnn26->layers[7] = LAYER_create(&M7xx0, &B7xx0, GET_NR_ROWS(M7xx0), GET_NR_COLS(M7xx0), relu);
    dnn26->layers[8] = LAYER_create(&M8xx0, &B8xx0, GET_NR_ROWS(M8xx0), GET_NR_COLS(M8xx0), none);
    dnn26->nr_layers = 9;
    DNN_allocate_temp_variables(dnn26);
    return dnn26;
}

DNN_T *DNN_create_instance27()
{
    DNN_T *dnn27 = NULL;
    dnn27 = malloc(sizeof(DNN_T));
    if(!dnn27) {
        fprintf(stderr, "[!] DNN_create_instance27() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn27->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn27->layers[0] = LAYER_create(&M0w0, &B0w0, GET_NR_ROWS(M0w0), GET_NR_COLS(M0w0), relu);
    dnn27->layers[1] = LAYER_create(&M1w0, &B1w0, GET_NR_ROWS(M1w0), GET_NR_COLS(M1w0), relu);
    dnn27->layers[2] = LAYER_create(&M2w0, &B2w0, GET_NR_ROWS(M2w0), GET_NR_COLS(M2w0), relu);
    dnn27->layers[3] = LAYER_create(&M3w0, &B3w0, GET_NR_ROWS(M3w0), GET_NR_COLS(M3w0), relu);
    dnn27->layers[4] = LAYER_create(&M4w0, &B4w0, GET_NR_ROWS(M4w0), GET_NR_COLS(M4w0), relu);
    dnn27->layers[5] = LAYER_create(&M5w0, &B5w0, GET_NR_ROWS(M5w0), GET_NR_COLS(M5w0), relu);
    dnn27->layers[6] = LAYER_create(&M6w0, &B6w0, GET_NR_ROWS(M6w0), GET_NR_COLS(M6w0), relu);
    dnn27->layers[7] = LAYER_create(&M7w0, &B7w0, GET_NR_ROWS(M7w0), GET_NR_COLS(M7w0), relu);
    dnn27->layers[8] = LAYER_create(&M8w0, &B8w0, GET_NR_ROWS(M8w0), GET_NR_COLS(M8w0), none);
    dnn27->nr_layers = 9;
    DNN_allocate_temp_variables(dnn27);
    return dnn27;
}

DNN_T *DNN_create_instance30()
{
    DNN_T *dnn30 = NULL;
    dnn30 = malloc(sizeof(DNN_T));
    if(!dnn30) {
        fprintf(stderr, "[!] DNN_create_instance30() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn30->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn30->layers[0] = LAYER_create(&M0f, &B0f, GET_NR_ROWS(M0f), GET_NR_COLS(M0f), gelu_v1);
    dnn30->layers[1] = LAYER_create(&M1f, &B1f, GET_NR_ROWS(M1f), GET_NR_COLS(M1f), relu);
    dnn30->layers[2] = LAYER_create(&M2f, &B2f, GET_NR_ROWS(M2f), GET_NR_COLS(M2f), relu);
    dnn30->layers[3] = LAYER_create(&M3f, &B3f, GET_NR_ROWS(M3f), GET_NR_COLS(M3f), none);
    dnn30->nr_layers = 4;
    DNN_allocate_temp_variables(dnn30);
    return dnn30;
}

// Formerly instance11
DNN_T *DNN_create_instance31()
{
    DNN_T *dnn31 = NULL;
    dnn31 = malloc(sizeof(DNN_T));
    if(!dnn31) {
        fprintf(stderr, "[!] DNN_create_instance31() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn31->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn31->layers[0] = LAYER_create(&M0x, &B0x, GET_NR_ROWS(M0x), GET_NR_COLS(M0x), gelu_v1);
    dnn31->layers[1] = LAYER_create(&M1x, &B1x, GET_NR_ROWS(M1x), GET_NR_COLS(M1x), gelu_v1);
    dnn31->layers[2] = LAYER_create(&M2x, &B2x, GET_NR_ROWS(M2x), GET_NR_COLS(M2x), relu);
    dnn31->layers[3] = LAYER_create(&M16x, &B16x, GET_NR_ROWS(M16x), GET_NR_COLS(M16x), none);
    dnn31->nr_layers = 4;
    DNN_allocate_temp_variables(dnn31);
    return dnn31;
}

// Formerly instance12
DNN_T *DNN_create_instance50()
{
    DNN_T *dnn50 = NULL;
    dnn50 = malloc(sizeof(DNN_T));
    if(!dnn50) {
        fprintf(stderr, "[!] DNN_create_instance12() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn50->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn50->layers[0] = LAYER_create(&M0b, &B0b, GET_NR_ROWS(M0b), GET_NR_COLS(M0b), gelu_v1);
    dnn50->layers[1] = LAYER_create(&M1b, &B1b, GET_NR_ROWS(M1b), GET_NR_COLS(M1b), none);
    dnn50->nr_layers = 2;
    DNN_allocate_temp_variables(dnn50);
    return dnn50;
}

// Formerly instance13
DNN_T *DNN_create_instance51()
{
    DNN_T *dnn51 = NULL;
    dnn51 = malloc(sizeof(DNN_T));
    if(!dnn51) {
        fprintf(stderr, "[!] DNN_create_instance51() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn51->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn51->layers[0] = LAYER_create(&M0d, &B0d, GET_NR_ROWS(M0d), GET_NR_COLS(M0d), gelu_v1);
    dnn51->layers[1] = LAYER_create(&M1d, &B1d, GET_NR_ROWS(M1d), GET_NR_COLS(M1d), relu);
    dnn51->layers[2] = LAYER_create(&M2d, &B2d, GET_NR_ROWS(M2d), GET_NR_COLS(M2d), gelu_v1);
    dnn51->layers[3] = LAYER_create(&M3d, &B3d, GET_NR_ROWS(M3d), GET_NR_COLS(M3d), none);
    dnn51->nr_layers = 4;
    DNN_allocate_temp_variables(dnn51);
    return dnn51;
}

// Formerly instance14
DNN_T *DNN_create_instance52()
{
    DNN_T *dnn52 = NULL;
    dnn52 = malloc(sizeof(DNN_T));
    if(!dnn52) {
        fprintf(stderr, "[!] DNN_create_instance52() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn52->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn52->layers[0] = LAYER_create(&M0e, &B0e, GET_NR_ROWS(M0e), GET_NR_COLS(M0e), gelu_v1);
    dnn52->layers[1] = LAYER_create(&M1e, &B1e, GET_NR_ROWS(M1e), GET_NR_COLS(M1e), gelu_v1);
    dnn52->layers[2] = LAYER_create(&M2e, &B2e, GET_NR_ROWS(M2e), GET_NR_COLS(M2e), gelu_v1);
    dnn52->layers[3] = LAYER_create(&M3e, &B3e, GET_NR_ROWS(M3e), GET_NR_COLS(M3e), relu);
    dnn52->layers[4] = LAYER_create(&M4e, &B4e, GET_NR_ROWS(M4e), GET_NR_COLS(M4e), relu);
    dnn52->layers[5] = LAYER_create(&M5e, &B5e, GET_NR_ROWS(M5e), GET_NR_COLS(M5e), relu);
    dnn52->layers[6] = LAYER_create(&M6e, &B6e, GET_NR_ROWS(M6e), GET_NR_COLS(M6e), relu);
    dnn52->layers[7] = LAYER_create(&M7e, &B7e, GET_NR_ROWS(M7e), GET_NR_COLS(M7e), relu);
    dnn52->layers[8] = LAYER_create(&M8e, &B8e, GET_NR_ROWS(M8e), GET_NR_COLS(M8e), none);
    dnn52->nr_layers = 9;
    DNN_allocate_temp_variables(dnn52);
    return dnn52;
}

/* Eurocrypt 2026 */

DNN_T *DNN_create_instance60()
{
    DNN_T *dnn60 = NULL;
    dnn60 = malloc(sizeof(DNN_T));
    if(!dnn60) {
        fprintf(stderr, "[!] DNN_create_instance60() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn60->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn60->layers[0] = LAYER_create(&M0Z, &B0Z, GET_NR_ROWS(M0Z), GET_NR_COLS(M0Z), relu);
    dnn60->layers[1] = LAYER_create(&M1Z, &B1Z, GET_NR_ROWS(M1Z), GET_NR_COLS(M1Z), relu);
    dnn60->layers[2] = LAYER_create(&M2Z, &B2Z, GET_NR_ROWS(M2Z), GET_NR_COLS(M2Z), relu);
    dnn60->layers[3] = LAYER_create(&M3Z, &B3Z, GET_NR_ROWS(M3Z), GET_NR_COLS(M3Z), relu);
    dnn60->layers[4] = LAYER_create(&M4Z, &B4Z, GET_NR_ROWS(M4Z), GET_NR_COLS(M4Z), relu);
    dnn60->layers[5] = LAYER_create(&M5Z, &B5Z, GET_NR_ROWS(M5Z), GET_NR_COLS(M5Z), relu);
    dnn60->layers[6] = LAYER_create(&M6Z, &B6Z, GET_NR_ROWS(M6Z), GET_NR_COLS(M6Z), relu);
    dnn60->layers[7] = LAYER_create(&M7Z, &B7Z, GET_NR_ROWS(M7Z), GET_NR_COLS(M7Z), relu);
    dnn60->layers[8] = LAYER_create(&M8Z, &B8Z, GET_NR_ROWS(M8Z), GET_NR_COLS(M8Z), none);
    dnn60->nr_layers = 9;
    DNN_allocate_temp_variables(dnn60);
    return dnn60;
}

DNN_T *DNN_create_instance61()
{
    DNN_T *dnn61 = NULL;
    dnn61 = malloc(sizeof(DNN_T));
    if(!dnn61) {
        fprintf(stderr, "[!] DNN_create_instance61() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn61->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn61->layers[0] = LAYER_create(&M0Z0, &B0Z0, GET_NR_ROWS(M0Z0), GET_NR_COLS(M0Z0), relu);
    dnn61->layers[1] = LAYER_create(&M1Z0, &B1Z0, GET_NR_ROWS(M1Z0), GET_NR_COLS(M1Z0), relu);
    dnn61->layers[2] = LAYER_create(&M2Z0, &B2Z0, GET_NR_ROWS(M2Z0), GET_NR_COLS(M2Z0), relu);
    dnn61->layers[3] = LAYER_create(&M3Z0, &B3Z0, GET_NR_ROWS(M3Z0), GET_NR_COLS(M3Z0), relu);
    dnn61->layers[4] = LAYER_create(&M4Z0, &B4Z0, GET_NR_ROWS(M4Z0), GET_NR_COLS(M4Z0), relu);
    dnn61->layers[5] = LAYER_create(&M5Z0, &B5Z0, GET_NR_ROWS(M5Z0), GET_NR_COLS(M5Z0), relu);
    dnn61->layers[6] = LAYER_create(&M6Z0, &B6Z0, GET_NR_ROWS(M6Z0), GET_NR_COLS(M6Z0), relu);
    dnn61->layers[7] = LAYER_create(&M7Z0, &B7Z0, GET_NR_ROWS(M7Z0), GET_NR_COLS(M7Z0), relu);
    dnn61->layers[8] = LAYER_create(&M8Z0, &B8Z0, GET_NR_ROWS(M8Z0), GET_NR_COLS(M8Z0), none);
    dnn61->nr_layers = 9;
    DNN_allocate_temp_variables(dnn61);
    return dnn61;
}

DNN_T *DNN_create_instance62()
{
    DNN_T *dnn62 = NULL;
    dnn62 = malloc(sizeof(DNN_T));
    if(!dnn62) {
        fprintf(stderr, "[!] DNN_create_instance62() failed to alloc memory.\n");
        return NULL;
    }
    memset(dnn62->layers, 0, sizeof(LAYER_T *) * MAX_NR_LAYERS);
    dnn62->layers[0] = LAYER_create(&M0Z1, &B0Z1, GET_NR_ROWS(M0Z1), GET_NR_COLS(M0Z1), relu);
    dnn62->layers[1] = LAYER_create(&M1Z1, &B1Z1, GET_NR_ROWS(M1Z1), GET_NR_COLS(M1Z1), relu);
    dnn62->layers[2] = LAYER_create(&M2Z1, &B2Z1, GET_NR_ROWS(M2Z1), GET_NR_COLS(M2Z1), relu);
    dnn62->layers[3] = LAYER_create(&M3Z1, &B3Z1, GET_NR_ROWS(M3Z1), GET_NR_COLS(M3Z1), relu);
    dnn62->layers[4] = LAYER_create(&M4Z1, &B4Z1, GET_NR_ROWS(M4Z1), GET_NR_COLS(M4Z1), relu);
    dnn62->layers[5] = LAYER_create(&M5Z1, &B5Z1, GET_NR_ROWS(M5Z1), GET_NR_COLS(M5Z1), relu);
    dnn62->layers[6] = LAYER_create(&M6Z1, &B6Z1, GET_NR_ROWS(M6Z1), GET_NR_COLS(M6Z1), relu);
    dnn62->layers[7] = LAYER_create(&M7Z1, &B7Z1, GET_NR_ROWS(M7Z1), GET_NR_COLS(M7Z1), relu);
    dnn62->layers[8] = LAYER_create(&M8Z1, &B8Z1, GET_NR_ROWS(M8Z1), GET_NR_COLS(M8Z1), none);
    dnn62->nr_layers = 9;
    DNN_allocate_temp_variables(dnn62);
    return dnn62;
}

void DNN_prepare_differentials_order123(DNN_T *dnn)
{
    int input_dimension = DNN_get_input_dimension(dnn);
    int output_dimension = DNN_get_output_dimension(dnn);
    int i;

    dnn->order123_vars.t0 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tm1 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tm2 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tm3 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tp1 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tp2 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.tp3 = gsl_vector_alloc(output_dimension);
    dnn->order123_vars.res = gsl_vector_alloc(output_dimension);
    assert(dnn->order123_vars.t0);
    assert(dnn->order123_vars.tm1);
    assert(dnn->order123_vars.tm2);
    assert(dnn->order123_vars.tm3);
    assert(dnn->order123_vars.tp1);
    assert(dnn->order123_vars.tp2);
    assert(dnn->order123_vars.tp3);
    assert(dnn->order123_vars.res);
    dnn->order123_vars.Xk = gsl_vector_alloc(input_dimension);
    dnn->order123_vars.EpsilonVeck = gsl_vector_alloc(input_dimension);
    for(i=0; i<NR_PTS_ORDER123; i++) {
        dnn->order123_vars.f[i] = gsl_vector_alloc(DNN_get_output_dimension(dnn));
        //~ assert(f[i]);
    }
}

void DNN_delete(DNN_T *dnn)
{
    int i;
    for(i=0; i<dnn->nr_layers; i++) {
        LAYER_delete(dnn->layers[i]);
    }
}

static __inline__
double extract_a0_from_v0v1(double v0, double v1)
{
    /* Simple function to extract the a0 out of (v0,v1) */
    int sign;

    if(v0 < 0)
        sign = -1;
    else
        sign = 1;
    // v1 is more precise since it is a square root (and not 3rd root).
    return sign * fabs(v1);
}

static __inline__
void DNN_compute_differentials_order_123_v1(DNN_T *dnn, gsl_vector *Xi, gsl_vector *EpsilonVec, double *df1_xi, double *df2_xi, double *df3_xi, int skip_df1)
{
    // Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
    // canonical base (with current_dim=i)
    // Note: EpsilonVec's norm is related to the precision between points.

    gsl_vector **f;
    gsl_vector *Xk;
    gsl_vector *EpsilonVeck;
    int nr_left_points=3;
    int i;

    Xk = DNN_diff123_get_Xk(dnn);
    EpsilonVeck = DNN_diff123_get_Epsilonk(dnn);
    f = DNN_diff123_get_f(dnn);

    for(i=0; i<nr_left_points;i++) {
        gsl_vector_memcpy(EpsilonVeck, EpsilonVec); // Ek = E
        gsl_vector_memcpy(Xk, Xi); // Xk = Xi
        gsl_vector_scale(EpsilonVeck, (nr_left_points-i)); // Ek = (nr_left_points-i) * Ek
        gsl_vector_sub(Xk, EpsilonVeck); // Xk  = Xk - Ek
        DNN_F(dnn, f[i], Xk, 0); // Yk = F(Xk)
    }

    DNN_F(dnn, f[nr_left_points], Xi, 0);

    for(i=0; i<nr_left_points; i++) {
        gsl_vector_memcpy(EpsilonVeck, EpsilonVec); // Ek = E
        gsl_vector_memcpy(Xk, Xi); // Xk = Xi
        gsl_vector_scale(EpsilonVeck, (1+i)); // Ek = (1+i) * Ek
        gsl_vector_add(Xk, EpsilonVeck); // Xk  = Xk + Ek
        DNN_F(dnn, f[nr_left_points+i+1], Xk, 0); // Yk = F(Xk)
    }

    // Formulas computed using:
    // https://web.media.mit.edu/~crtaylor/calculator.html
    i = nr_left_points;

    gsl_vector *t0,*tm1,*tm2,*tm3,*tp1,*tp2,*tp3,*res;
    t0 = DNN_diff123_get_t0(dnn);
    tm1 = DNN_diff123_get_tm1(dnn);
    tm2 = DNN_diff123_get_tm2(dnn);
    tm3 = DNN_diff123_get_tm3(dnn);
    tp1 = DNN_diff123_get_tp1(dnn);
    tp2 = DNN_diff123_get_tp2(dnn);
    tp3 = DNN_diff123_get_tp3(dnn);
    res = DNN_diff123_get_res(dnn);

    if(!skip_df1) {
        // df1_xi = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2]);
        gsl_vector_memcpy(tp1, f[i+1]);
        gsl_vector_scale(tp1, 8);
        gsl_vector_memcpy(tm1, f[i-1]);
        gsl_vector_scale(tm1, -8);
        gsl_vector_memcpy(tp2, f[i+2]);
        gsl_vector_scale(tp2, -1);
        gsl_vector_memcpy(tm2, f[i-2]);
        gsl_vector_scale(tm2, 1);
        gsl_vector_set_zero(res);
        gsl_vector_add(res, tm2);
        gsl_vector_add(res, tm1);
        gsl_vector_add(res, tp1);
        gsl_vector_add(res, tp2);
        *df1_xi = gsl_vector_get(res, 0);
    } else
        *df1_xi = 0;

    // df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2]);
    gsl_vector_memcpy(t0, f[i]);
    gsl_vector_scale(t0, -30);
    gsl_vector_memcpy(tp1, f[i+1]);
    gsl_vector_scale(tp1, 16);
    gsl_vector_memcpy(tm1, f[i-1]);
    gsl_vector_scale(tm1, 16);
    gsl_vector_memcpy(tp2, f[i+2]);
    gsl_vector_scale(tp2, -1);
    gsl_vector_memcpy(tm2, f[i-2]);
    gsl_vector_scale(tm2, -1);
    gsl_vector_set_zero(res);
    gsl_vector_add(res, tm2);
    gsl_vector_add(res, tm1);
    gsl_vector_add(res, t0);
    gsl_vector_add(res, tp1);
    gsl_vector_add(res, tp2);
    *df2_xi = gsl_vector_get(res, 0);

    // df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3]);
    gsl_vector_memcpy(tm3, f[i-3]);
    gsl_vector_scale(tm3, 1);
    gsl_vector_memcpy(tm2, f[i-2]);
    gsl_vector_scale(tm2, -8);
    gsl_vector_memcpy(tm1, f[i-1]);
    gsl_vector_scale(tm1, 13);
    gsl_vector_memcpy(tp1, f[i+1]);
    gsl_vector_scale(tp1, -13);
    gsl_vector_memcpy(tp2, f[i+2]);
    gsl_vector_scale(tp2, 8);
    gsl_vector_memcpy(tp3, f[i+3]);
    gsl_vector_scale(tp3, -1);
    gsl_vector_set_zero(res);
    gsl_vector_add(res, tm3);
    gsl_vector_add(res, tm2);
    gsl_vector_add(res, tm1);
    gsl_vector_add(res, tp1);
    gsl_vector_add(res, tp2);
    gsl_vector_add(res, tp3);
    *df3_xi = gsl_vector_get(res, 0);
    return;
}

#if 0
static __inline__
void update_Xi(gsl_vector *Xi)
{
    int j;
    double N=0.0;

    for(j=0; j<Xi->size; j++) {
        double xi_j = gsl_vector_get(Xi, j);
        gsl_vector_set(Xi, j, xi_j+xi_j/N);
    }
}
#endif

// 0 allocation, parfait.
static __inline__
int DNN_check_linearity(DNN_T *dnn, gsl_vector *X0, gsl_vector *X1)
{
    /*
     * Checks if the two points belong to a linear zone.
     */

    double sensitivity = 1e-13;

    gsl_vector *x = DNN_get_input_vector(dnn);
    gsl_vector *y = DNN_get_output_vector(dnn);
    double y0, y1, y2, q;

    // Y0 = self.F(X0)
    gsl_vector_memcpy(x, X0);
    DNN_F(dnn, y, x, 0);
    y0 = gsl_vector_get(y,0);

    // Y1 = self.F(X0 + X1)
    gsl_vector_memcpy(x, X0);
    gsl_vector_add(x, X1);
    DNN_F(dnn, y, x, 0);
    y1 = gsl_vector_get(y,0);

    // Y2 = self.F(X0 - X1)
    gsl_vector_memcpy(x, X0);
    gsl_vector_sub(x, X1);
    DNN_F(dnn, y, x, 0);
    y2 = gsl_vector_get(y,0);

    q = (y1+y2)/y0;
    if (fabs(q - 2.0) <= sensitivity) {
        return 1;
    }
    return 0;
}

// 1 seule alloc à virer.
static __inline__
int DNN_get_linear_function(DNN_T *dnn, gsl_vector *Xi, int radius, double epsilon, gsl_vector *Mi, double *Bi)
{
    /*
    Returns the (Fi,Bi) in the area around Xi.
    Calculation is performed by using a radius parameter that could
    be tweaked.
    */

    int input_dimension = DNN_get_input_dimension(dnn);
    double s = 0.0;
    double y0, y1, y2, y3, wi;
    gsl_vector *epsEi = gsl_vector_alloc(input_dimension);
    gsl_vector *x = DNN_get_input_vector(dnn);
    gsl_vector *y = DNN_get_output_vector(dnn);
    gsl_vector *Ei = NULL;
    int i;

    for(i=0; i<input_dimension; i++) {

        Ei = DNN_get_Ei(dnn, i);
        gsl_vector_memcpy(epsEi, Ei);
        // epsEi = radius*Ei
        gsl_vector_set(epsEi, i, radius);

        if(!DNN_check_linearity(dnn, Xi, epsEi)) {
            gsl_vector_free(epsEi);
            return -1;
        }

        // Y0 = dnn_obj.F(Xi-2*epsilon*Ei)[0])
        gsl_vector_memcpy(x, Ei);
        gsl_blas_dscal(-2*epsilon, x);
        gsl_blas_daxpy(1.0, Xi, x);
        DNN_F(dnn, y, x, 0);
        y0 = gsl_vector_get(y,0);

        // Y1 = dnn_obj.F(Xi-1*epsilon*Ei)[0])
        gsl_vector_memcpy(x, Ei);
        gsl_blas_dscal(-1*epsilon, x);
        gsl_blas_daxpy(1.0, Xi, x);
        DNN_F(dnn, y, x, 0);
        y1 = gsl_vector_get(y,0);

        // Y2 = dnn_obj.F(Xi+1*epsilon*Ei)[0])
        gsl_vector_memcpy(x, Ei);
        gsl_blas_dscal(epsilon, x);
        gsl_blas_daxpy(1.0, Xi, x);
        DNN_F(dnn, y, x, 0);
        y2 = gsl_vector_get(y,0);

        // Y3 = dnn_obj.F(Xi+2*epsilon*Ei)[0])
        gsl_vector_memcpy(x, Ei);
        gsl_blas_dscal(2*epsilon, x);
        gsl_blas_daxpy(1.0, Xi, x);
        DNN_F(dnn, y, x, 0);
        y3 = gsl_vector_get(y,0);

        wi = (-y3+8*y2-8*y1+y0);
        gsl_vector_set(Mi,i,wi/(12*epsilon));

    }

    gsl_blas_ddot(Xi, Mi, &s);
    gsl_vector_memcpy(x, Xi);
    DNN_F(dnn, y, x, 0);
    // Bi = dnn_obj.F(Xi)[0]-s;
    *Bi = (gsl_vector_get(y,0) - s);
    gsl_vector_free(epsEi);
    return 0;
}

// 0 allocation.
static __inline__
int small_siever0(DNN_T *dnn, gsl_vector *Xi, gsl_vector *E0, gsl_vector *Ei, double *v0, double *delta)
{
    /*
    Very fast primitive in to throw away the zones that have no
    potential for our search.
    */

    double v0t, v1t, deltat;
    double df1_x0, df2_x0, df3_x0;
    double df1_xi, df2_xi, df3_xi;
    *v0 = 0;
    *delta = 0;

    DNN_compute_differentials_order_123_v1(dnn, Xi, E0, &df1_x0, &df2_x0, &df3_x0, 1);
    DNN_compute_differentials_order_123_v1(dnn, Xi, Ei, &df1_xi, &df2_xi, &df3_xi, 1);

    if(df3_x0 == 0 || df2_x0 == 0) {
        return 0;
    }

    if((df2_xi/df2_x0) < 0) {
        return 1;
    }

    v0t = cbrt(df3_xi/df3_x0);
    v1t = sqrt(df2_xi/df2_x0);

    if(v0t == 1.0 || v1t == 1.0) {
        return 0;
    }

    deltat = fabs(fabs(v0t)-v1t);
    *v0 = v0t;
    *delta = deltat;
    return 2;
}

// reload
static __inline__
int small_siever1(DNN_T *dnn, gsl_vector *Xi, gsl_vector *old_signature, double epsilon)
{
    /*
    Very fast primitive to reload entirely a signature.
    This is mostly done because of the truncation mode.
    */

    int input_dimension = DNN_get_input_dimension(dnn);
    double v0, v1;
    double df1_x0, df2_x0, df3_x0;
    double df1_xi, df2_xi, df3_xi;
    int i;

    gsl_vector *E0 = gsl_vector_alloc(input_dimension);
    gsl_vector_set_zero(E0);
    gsl_vector_set(E0, 0, epsilon);

    gsl_vector *Ei = gsl_vector_alloc(input_dimension);

    int nr_coefs0 = 0;
    for(i=1; i<input_dimension; i++) {

        gsl_vector_set_zero(Ei);
        gsl_vector_set(Ei, i, epsilon);

        DNN_compute_differentials_order_123_v1(dnn, Xi, E0, &df1_x0, &df2_x0, &df3_x0, 1);
        DNN_compute_differentials_order_123_v1(dnn, Xi, Ei, &df1_xi, &df2_xi, &df3_xi, 1);

        if(df3_x0 == 0 || df2_x0 == 0) {
            nr_coefs0 += 1;
            continue;
        }

        if((df2_xi/df2_x0) < 0) {
            nr_coefs0 += 1;
            continue;
        }

        v0 = cbrt(df3_xi/df3_x0);
        v1 = sqrt(df2_xi/df2_x0);

        if(v0 == 1.0 || v1 == 1.0) {
            nr_coefs0 += 1;
            continue;
        }

#if 0
        double old_value = gsl_vector_get(old_signature, i);
#endif
        double new_value = extract_a0_from_v0v1(v0, v1);
        gsl_vector_set(old_signature, i, new_value);
#if 0
        printf("replacing %f with %f\n", old_value, new_value);
#endif
    }
    return nr_coefs0;
}

int DNN_get_random_point_of_hyperplan(DNN_T *dnn, gsl_vector *Xi, gsl_vector *sig, double bj, int low_boundary, int high_boundary)
{
    /*
     * Being given an hyperplan (Sijk,bij) computes P such as
     * P belongs to the hyperplan and P has coefficients in [0,boundary]
     */

    int input_dimension = DNN_get_input_dimension(dnn);
    double s;
    int i;

    double sig_last_coef = gsl_vector_get(sig, input_dimension-1);
    if(sig_last_coef == 0) {
        return -1;
    }

    //  P = [ (-1)**(np.random.randint(2))*((high_boundary-low_boundary)*np.random.ranf() + low_boundary) for i in range(len(mij)-1) ]
    for(i=0; (size_t)i<(Xi->size)-1; i++) {
        double val = pow(-1,rand()&1)*((high_boundary-low_boundary)*get_random_double() + low_boundary);
        gsl_vector_set(Xi, i, val);
    }

    // Little hack to be able to use gsl_blas_ddot()
    gsl_vector_set(sig, input_dimension-1, 0);
    gsl_vector_set(Xi, input_dimension-1, 0);
    s = 0.0;
    gsl_blas_ddot(Xi, sig, &s);
    s += bj;
    gsl_vector_set(sig, input_dimension-1, sig_last_coef);                   // Sig[-1] = mij[-1]
    gsl_vector_set(Xi, input_dimension-1, -(double)s/(double)sig_last_coef); // Xi[-1] = -sign*s/mij[-1]
    return 0;
}

static __inline__
double get_signature_correlation(gsl_vector *x, gsl_vector *y)
{
    /*
    Signatures are arrays [ 1, a0, a1, ... ]
    Computes the correlation between two such objects however since these
    signatures might be incomplete, we only considere the non 0 coefficients.
    */

    assert(x->size == y->size);
    double rmsdiff = 0.0;
    int i, nr_elts = 0;
    double xi,yi;

    for(i=0; i<x->size; i++){
        xi = fabs(gsl_vector_get(x,i));
        yi = fabs(gsl_vector_get(y,i));
        if(xi != 0.0 && yi != 0.0) {
            nr_elts += 1;
            rmsdiff += pow((xi-yi),2);
        }
    }
    return sqrt(rmsdiff) / nr_elts;
}


double *R;
int M = 0;   // dimension d'entrée
int L = 64;     // longueur de hash (bits)

static __inline__
void DNN_simhash_create(int input_dimension)
{
    int i;

    M = input_dimension;
    R = malloc(64 * input_dimension * sizeof(double));
    assert(R);

    for(i=0; i<64*input_dimension; i++) {
        R[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }
    return;
}

static __inline__
uint64_t DNN_simhash_compute(gsl_vector *x)
{
    uint64_t signature = 0ULL;
    int i,j;

    assert(M);
    assert(R);

    for(i=0; i<64; i++) {
        double dot = 0.0;
        int offset = i * M;

        for(j=0; j<M; j++) {
            dot += R[offset + j] * gsl_vector_get(x,j);
        }

        signature <<= 1;
        if(dot >= 0)
            signature |= 1ULL;
    }

    return signature;
}

static __inline__
int hamming_distance(uint64_t a, uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

char dbg_tag2[] = "[debug] fastimprover0:";

// TODO: truncation.

#define NR_MAX_POINTS 16
int DNN_fast_lza_wrapper(DNN_T *dnn, double epsilon, int radius, double coef, int max_distance, double *points, int nr_points, double *old_sig_as_buffer, double *new_sig_as_buffer, double *new_bj, int seed, int reload, int verbose)
{
    gsl_vector *E0, *E1, *Xi;
    // gsl_vector *X1 = NULL, *X2 = NULL;
    int input_dimension;
    int nr_rand_points_iter = 128;
    int i, j, ret, retf=-1;
    double df1_x0, df2_x0, df3_x0;
    double df1_x1, df2_x1, df3_x1;
    double B1, B2;
    double a0;
    double ai;
    double corr = 0;
    int d;
    double v0 = 0, delta = 0;
    gsl_vector *Xi_points[NR_MAX_POINTS];
    int nr_points_sieved = 0;

    // initialisation des variables
    *new_bj = 0.0;

    assert(dnn);
    srand((unsigned int)seed);
    input_dimension = DNN_get_input_dimension(dnn);
    DNN_simhash_create(input_dimension);

    E0 = gsl_vector_alloc(input_dimension);
    E1 = gsl_vector_alloc(input_dimension);
    assert(E0);
    assert(E1);
    gsl_vector *M1 = gsl_vector_alloc(input_dimension); // No free for now.
    gsl_vector *M2 = gsl_vector_alloc(input_dimension); // No free for now.
    assert(M1);
    assert(M2);

    gsl_vector *new_signature = gsl_vector_alloc(input_dimension);
    gsl_vector *original_signature = gsl_vector_alloc(input_dimension);
    gsl_vector *V = gsl_vector_alloc(input_dimension);

    gsl_vector_set_zero(E0);
    gsl_vector_set(E0, 0, epsilon);
    gsl_vector_set_zero(E1);
    gsl_vector_set(E1, 1, epsilon);

    int M1_is_found, M2_is_found;

    for(i=0; i<DNN_get_input_dimension(dnn); i++)
        gsl_vector_set(original_signature, i, old_sig_as_buffer[i]);

    if(verbose) {
        printf("%s working on (%.4f, %.4f, %.4f, %.4f, ...)\n", dbg_tag2,
                                                                gsl_vector_get(original_signature,0),
                                                                gsl_vector_get(original_signature,1),
                                                                gsl_vector_get(original_signature,2),
                                                                gsl_vector_get(original_signature,3));
    }

    gsl_vector_memcpy(V, original_signature);
    double v_norm = gsl_blas_dnrm2(V);
    gsl_blas_dscal(1/v_norm, V);

    memset(Xi_points, 0, sizeof(Xi_points));
    if(nr_points == 0) {
        if(verbose) {
            printf("%s no points in the wait list...\n", dbg_tag2);
        }
    } else {
        if(verbose)
            printf("%s %d points were provided!\n", dbg_tag2, nr_points);
        for(int point_idx=0; point_idx<nr_points; point_idx++) {
            gsl_vector *Xi = gsl_vector_alloc(input_dimension);
            for(i=0; i<DNN_get_input_dimension(dnn); i++)
                gsl_vector_set(Xi, i, points[input_dimension*point_idx+i]);
            Xi_points[nr_points_sieved] = Xi;
            nr_points_sieved +=1;
        }
    }

    if(reload) {
        for(i=0; i<nr_points;i++) {
            int reload_score = small_siever1(dnn, Xi_points[i], original_signature, epsilon);
            if(verbose)
                printf("%s reload score: %d\n", dbg_tag2, reload_score);
            if(reload_score == 0)
                break;
        }
    }

    // Here we provide a pool of additional points as the original points
    // might not be precise enough and usually we need a little bit more
    // than the other points to make it work.
    // Advantage of this method: since we are generating random points
    // this works well with hyperplanes of the layer0 by definition not
    // so well with the others because the hyperplanes of the other layers
    // only exist in some very small areas.
    for(j=0; j<nr_rand_points_iter; j++) {
        if(nr_points_sieved == NR_MAX_POINTS)
            break;
        gsl_vector *Xi = gsl_vector_alloc(input_dimension);
        DNN_get_random_point_of_hyperplan(dnn, Xi, original_signature, 0, 16, 4096); // TODO.

        ret = small_siever0(dnn, Xi, E0, E1, &v0, &delta);
        if(ret == 2 && delta <= 1e-3 && fabs(v0 - gsl_vector_get(original_signature, 1)) <= 1e-2) {
            Xi_points[nr_points_sieved] = Xi;
            nr_points_sieved +=1;
        }
    }

    if(verbose)
        printf("%s: attacking with %d points\n", dbg_tag2, nr_points_sieved);

    Xi = gsl_vector_alloc(input_dimension);
    for(j=0; j<nr_points_sieved; j++) {

        //~ printf("j=%d, coef=%f, max=%d\n", j, coef, max_distance);
        // X0,mode in points
        gsl_vector *X0 = Xi_points[j];

        M1_is_found = 0;
        for(i=0; i<max_distance; i++) {
            // Xi = X0 - coef*i*V
            gsl_vector_memcpy(Xi, V);
            gsl_blas_dscal(-1*coef*i, Xi);
            gsl_blas_daxpy(1.0, X0, Xi);
            // Computes the differentials and take decisions!
            DNN_compute_differentials_order_123_v1(dnn, Xi, E0, &df1_x0, &df2_x0, &df3_x0, 1);
            DNN_compute_differentials_order_123_v1(dnn, Xi, E1, &df1_x1, &df2_x1, &df3_x1, 1);

            if(df3_x0 == 0 || df2_x0 == 0 || df3_x1 == df3_x0 || df2_x1 == df2_x0) {
                //~ printf("ici.1\n");
                //~ printf("%.15f %.15f %.15f %.15f %.15f %.15f\n", df1_x0, df1_x1, df2_x0, df2_x1, df3_x0, df3_x1);
                ret = DNN_get_linear_function(dnn, Xi, radius, epsilon, M1, &B1);
                if(ret<0) {
                    //~ printf("Dropped...\n");
                    continue;
                }
                if(verbose) {
                    printf("%s found a point in the linear area after %d attempts\n", dbg_tag2, i);
                    printf("%s F1: M=(%.4f, %.4f, %.4f, %.4f ...) B=%.4f\n", dbg_tag2, gsl_vector_get(M1,0), gsl_vector_get(M1,1), gsl_vector_get(M1,2), gsl_vector_get(M1,3), B1);
                }
                M1_is_found=1;
                //~ X1 = Xi;
                break;
            }

        }

        if(!M1_is_found)
            continue;

        M2_is_found = 0;
        for(i=0; i<max_distance; i++) {

            //~ Xi = X0 + coef*i*V
            gsl_vector_memcpy(Xi, V);
            gsl_blas_dscal(coef*i, Xi);
            gsl_blas_daxpy(1.0, X0, Xi);

            DNN_compute_differentials_order_123_v1(dnn, Xi, E0, &df1_x0, &df2_x0, &df3_x0, 1);
            DNN_compute_differentials_order_123_v1(dnn, Xi, E1, &df1_x1, &df2_x1, &df3_x1, 1);

            if(df3_x0 == 0 || df2_x0 == 0 || df3_x1 == df3_x0 || df2_x1 == df2_x0) {

                ret = DNN_get_linear_function(dnn, Xi, radius, epsilon, M2, &B2);
                if(ret<0) {
                    //~ printf("Dropped...\n");
                    continue;
                }
                if(verbose) {
                    printf("%s found a point in the linear area after %d attempts\n", dbg_tag2, i);
                    printf("%s F2: M=(%.4f, %.4f, %.4f, %.4f ...) B=%.4f\n", dbg_tag2, gsl_vector_get(M2,0), gsl_vector_get(M2,1), gsl_vector_get(M2,2), gsl_vector_get(M2,3), B2);
                }
                M2_is_found = 1;
                //~ X2 = Xi;
                break;
            }

        }

        if(!M2_is_found)
            continue;

        a0 = gsl_vector_get(M2,0) - gsl_vector_get(M1,0);
        if(a0 == 0.0) {
            if(verbose)
                printf("%s weird case of M1=M2\n", dbg_tag2);
            continue;
        }

        gsl_vector_set(new_signature, 0, 1.0);
        for(i=1; i<input_dimension; i++) {
            ai = gsl_vector_get(M2,i) - gsl_vector_get(M1,i);
            ai /= a0;
            gsl_vector_set(new_signature, i, ai);
        }

        if(verbose)
            printf("%s found (%.10f, %.10f, %.10f, %.10f ...)\n", dbg_tag2, gsl_vector_get(new_signature,0), gsl_vector_get(new_signature,1), gsl_vector_get(new_signature,2), gsl_vector_get(new_signature,3));

        /*
         * We now need to check that this signature is consistent.
         * This first test is the most satisfying but also the most
         * difficult to satisfy therefore it will only be useful when
         * the signature is too fuzzy.
         */

        int count = 0;
        for(i=0; i<input_dimension; i++) {
            if(fabs(gsl_vector_get(new_signature, i) - gsl_vector_get(original_signature, i)) < 1e-3) {
                count += 1;
            }
        }

        if(count != input_dimension) {
            // If this didn't work then perhaps one of the coefficient
            // was slightly wrong. We may still save the day.
            uint64_t h_new = DNN_simhash_compute(new_signature);
            uint64_t h_old = DNN_simhash_compute(original_signature);
            d = hamming_distance(h_old, h_new);
            corr = get_signature_correlation(original_signature, new_signature);
            if(d > 5 && corr > 1e-4) {
                if(verbose)
                    printf("\t-> Rejecting (%.4f, %.4f, %.4f, %.4f ...) (d:%d, corr:%.4e)\n", gsl_vector_get(new_signature,0), gsl_vector_get(new_signature,1), gsl_vector_get(new_signature,2), gsl_vector_get(new_signature,3), d, corr);
                continue;
            }
        }

        if(count == input_dimension) {
            printf("\t-> Accepting (%.4f, %.4f, %.4f, %.4f ...) with tol:1e-3\n", gsl_vector_get(new_signature,0), gsl_vector_get(new_signature,1), gsl_vector_get(new_signature,2), gsl_vector_get(new_signature,3));
        }
        else {
            printf("\t-> Accepting (%.4f, %.4f, %.4f, %.4f ...) with (d:%d corr:%.4e)\n", gsl_vector_get(new_signature,0), gsl_vector_get(new_signature,1), gsl_vector_get(new_signature,2), gsl_vector_get(new_signature,3), d, corr);
        }

        for(i=0; i<input_dimension; i++) {
            new_sig_as_buffer[i] = gsl_vector_get(new_signature, i);
        }
        *new_bj = (B2-B1)/a0;

        if(verbose)
            printf("%s successfully found bij: %.12f\n", dbg_tag2, *new_bj);

        retf = 0;
        goto bye;
    }

    if(verbose) {
        printf("%s failed to improve {original_signature}\n", dbg_tag2);
    }

bye:
    // Free memory
    gsl_vector_free(E0);
    gsl_vector_free(E1);
    gsl_vector_free(new_signature);
    gsl_vector_free(original_signature);
    gsl_vector_free(V);
    gsl_vector_free(Xi);
    for(i=0; i<nr_points_sieved; i++) {
        gsl_vector_free(Xi_points[i]);
    }
    free(R);
    return retf;
}

char dbg_tag1[] = "[debug] fastsiever:";

gsl_rng * r = NULL;

int DNN_siever_run_wrapper(DNN_T *dnn, int nr_attempts, int boundary, double epsilon, double alpha0, int seed, int ref_index, int truncation, double *candidates, int *nr_neurons, int verbose)
{
    gsl_vector **Ei = NULL;
    int *ei_indexes = NULL;
    gsl_vector *hyperplan_signature = NULL;
    gsl_vector *X1 = NULL, *Xi = NULL;
    int nr_matches = 0;
    int nr_div_by_0 = 0;
    int nr_non_linear = 0;
    int nr_sqrt_neg = 0;
    int input_dimension, nr_dims_required;
    int ret = 0;

    double df1_x0, df2_x0, df3_x0;
    double df1_xi, df2_xi, df3_xi;
    double delta, a1, ai;
    double v0,v1;
    int i, j, idx;

    assert(dnn);

    // PRNG stuff.
    srand((unsigned int)seed);
    gsl_rng_env_setup();
    r = gsl_rng_alloc(gsl_rng_default);
    gsl_rng_set(r, (unsigned long int)seed+42);

    input_dimension = DNN_get_input_dimension(dnn);
    memset(candidates, 0, nr_attempts*2*input_dimension*sizeof(double));
    double *p_candidates = (double *)candidates;

    assert(input_dimension < 8192);
    assert(input_dimension > 0 && ref_index < input_dimension);
    printf("REF INDEX: %d\n",ref_index);

    hyperplan_signature = gsl_vector_alloc(input_dimension);
    if(!hyperplan_signature) {
        printf("%s error: out of memory...\n", dbg_tag1);
        ret = -1;
        goto bye;
    }

    X1 = gsl_vector_alloc(input_dimension);
    if(!X1) {
        printf("%s error: out of memory...\n", dbg_tag1);
        ret = -1;
        goto bye;
    }

    Xi = gsl_vector_alloc(input_dimension);
    if(!Xi) {
        printf("%s error: out of memory...\n", dbg_tag1);
        ret = -1;
        goto bye;
    }

    Ei = malloc(sizeof(gsl_vector *)*input_dimension);
    if(!Ei) {
        printf("%s error: out of memory...\n", dbg_tag1);
        ret = -1;
        goto bye;
    }

    for(i=0; i<input_dimension; i++) {
        Ei[i] = gsl_vector_alloc(input_dimension);
        assert(Ei[i]); // TODO.
        gsl_vector_set_zero(Ei[i]);
        gsl_vector_set(Ei[i], i, epsilon);
    }

    ei_indexes = malloc(sizeof(int) * (input_dimension-1));
    if(!ei_indexes) {
        printf("%s error: out of memory...\n", dbg_tag1);
        ret = -1;
        goto bye;
    }

    j=0;
    for(i=0; i<input_dimension; i++) {
        if(i == ref_index)
            continue;
        ei_indexes[j] = i;
        j++;
    }

    nr_dims_required = input_dimension;
    if(truncation && input_dimension > truncation && truncation > 2) {
        nr_dims_required = truncation;
    }

    for(idx=0; idx<nr_attempts; idx++) {

        get_random_vector2(X1, boundary);
        get_random_vector2(Xi, boundary);
        gsl_vector_sub(Xi, X1); // Xi = Xi-X1

        DNN_compute_differentials_order_123_v1(dnn, Xi, Ei[ref_index], &df1_x0, &df2_x0, &df3_x0, 1);
        DNN_compute_differentials_order_123_v1(dnn, Xi, Ei[ei_indexes[0]], &df1_xi, &df2_xi, &df3_xi, 1);

        if(df3_x0 == 0 || df2_x0 == 0){
            nr_div_by_0 += 1;
            if(verbose)
                printf("%s found a point in the linear area (1/2)\n", dbg_tag1);
            continue;
        }

        if((df2_xi/df2_x0) < 0){
            nr_sqrt_neg += 1;
            if(verbose)
                printf("%s square root of negative number.\n", dbg_tag1);
            continue;
        }

        v0 = cbrt(df3_xi/df3_x0);
        v1 = sqrt(df2_xi/df2_x0);

        if(v0 == 1.0 || v1 == 1.0){
            nr_div_by_0 += 1;
            if(verbose)
                printf("%s found a point in the linear area (2/2)\n", dbg_tag1);
            continue;
        }

        delta = fabs(fabs(v0)-v1);
        if(delta > alpha0){
            nr_non_linear += 1;
            if(verbose)
                printf("%s adjacent neurons are not in linear states (%.5f vs %.5f)\n", dbg_tag1, v0, v1);
            continue;
        }

        if(verbose)
            printf("%s got a match!\n", dbg_tag1);

        a1 = extract_a0_from_v0v1(v0,v1);
        gsl_vector_set_zero(hyperplan_signature);
        gsl_vector_set(hyperplan_signature, ref_index, 1);
        gsl_vector_set(hyperplan_signature, ei_indexes[0], a1);
        if(verbose) {
            printf("%s -- a0: 1.0\n", dbg_tag1);
            printf("%s -- a1: %.12f: (%.12f, %.12f)\n", dbg_tag1, a1, v0, v1);
        }

        double sum_delta_i = 0.0;
        int nr_delta_i = 0;
        double delta_i;

        for(i=0; i<nr_dims_required-2; i++){
            DNN_compute_differentials_order_123_v1(dnn, Xi, Ei[ei_indexes[1+i]], &df1_xi, &df2_xi, &df3_xi, 1);
            if(df2_xi/df2_x0 < 0) {
                if(verbose)
                    printf("%s -- a%d: is kicked! (sqrt < 0)\n", dbg_tag1, i);
                continue;
            }
            v0 = cbrt(df3_xi/df3_x0);
            v1 = sqrt(df2_xi/df2_x0);
            delta_i = fabs(fabs(v0)-v1);
            sum_delta_i += delta_i;
            ai = extract_a0_from_v0v1(v0,v1);
            gsl_vector_set(hyperplan_signature, ei_indexes[1+i], ai);
            nr_delta_i += 1;
            if(verbose)
                printf("%s -- a%d: %.12f: (%.12f, %.12f)\n", dbg_tag1, i+2, ai, v0, v1);
        }

        // At this point we may have something like this: (..., 1, ...)
        // Therefore since we want (1, ...), we divide all the coefficiens by a0)
        double normalization_coef = gsl_vector_get(hyperplan_signature, 0);
        if(normalization_coef == 0.0) {
            if(verbose)
                printf("%s dropping sample (divide by zero)\n", dbg_tag1);
            continue;
        }

        for(i=0; i<nr_dims_required; i++){
            double current_coef = gsl_vector_get(hyperplan_signature, i);
            gsl_vector_set(hyperplan_signature, i, current_coef/normalization_coef);
        }

        sum_delta_i /= (double)nr_delta_i;
        if(sum_delta_i > 0.1 || ((float)nr_delta_i/(nr_dims_required-2)) < 0.9) {
            if(verbose)
                printf("%s dropping sample (sum_delta_i: %f, rate(a_i): %.2f\n", dbg_tag1, sum_delta_i, ((float)nr_delta_i/(nr_dims_required-2)));
            continue;
        }

        // export the point
        assert(input_dimension == Xi->size);
        for(i=0; i<input_dimension; i++) {
            *p_candidates++ = gsl_vector_get(Xi, i);
        }
        assert(input_dimension == hyperplan_signature->size);
        for(i=0; i<input_dimension; i++) {
            *p_candidates++ = gsl_vector_get(hyperplan_signature, i);
        }
        nr_matches += 1;
    }

    *nr_neurons = nr_matches;

bye:
    // Free the objects
    if(Xi)
        gsl_vector_free(Xi);
    if(hyperplan_signature)
        gsl_vector_free(hyperplan_signature);
    if(Ei) {
        for(i=0; i<input_dimension; i++) {
            gsl_vector_free(Ei[i]);
        }
        free(Ei);
    }
    if(ei_indexes)
        free(ei_indexes);
    return ret;
}

void DNN_F_wrapper(DNN_T *dnn, double *x_array, int x_size, double *y_array, int y_size)
{
    gsl_vector *x = DNN_get_input_vector(dnn);
    gsl_vector *y = DNN_get_output_vector(dnn);
    int i;

    assert(dnn);
    assert(x_array);
    assert(y_array);
#if 0
    printf("Fail? %d vs %d ; %d vs %d\n", x_size, DNN_get_input_dimension(dnn), y_size, DNN_get_output_dimension(dnn));
#endif
    assert(x_size == DNN_get_input_dimension(dnn));
    assert(y_size == DNN_get_output_dimension(dnn));

    if(!x || !y) {
        return;
    }

    for(i=0; i<x_size; i++) {
        gsl_vector_set(x, i, x_array[i]);
    }

    DNN_F(dnn, y, x, 0);
    for(i=0; i<y_size; i++) {
        y_array[i] = gsl_vector_get(y, i);
    }
}

void LAYER_apply_fa(LAYER_T *layer, gsl_vector *y, gsl_vector *x)
{
    size_t i;
    assert(layer);
    assert(x);
    assert(y);
    assert(y->size == x->size);
    gsl_vector_set_zero(y);
    for(i=0; i<y->size; i++) {
        gsl_vector_set(y, i, layer->f(gsl_vector_get(x, i)));
    }
    return;
}

void LAYER_apply_affine(LAYER_T *layer, gsl_vector *y, gsl_vector *x)
{
    assert(layer);
    assert(y);
    assert(x);

    // y = Mi*x
    gsl_vector_set_zero(y);
    gsl_blas_dgemv(CblasNoTrans, 1.0, layer->Mi, x, 0.0, y);
    // y += Bi
    gsl_blas_daxpy(1.0, layer->Bi, y);
    return;
}

void DNN_F(DNN_T *dnn, gsl_vector *y, gsl_vector *x, int verbose)
{
    int i;
    size_t j;
    gsl_vector *x0 = x;
    gsl_vector *y1 = NULL, *y2 = NULL;
    LAYER_T *current_layer;

    assert(dnn);
    assert(x);

    for(i=0; i<dnn->nr_layers; i++) {
        current_layer = dnn->layers[i];
        y1 = LAYER_get_affine_output_vector(current_layer);
        LAYER_apply_affine(current_layer, y1, x0);
        if(verbose) {
            printf("layer %d:\n  ", i);
            for(j=0; j<y1->size; j++){
                printf("%lf ", gsl_vector_get(y1, j));
            }
            printf("\n");
        }

        y2 = LAYER_get_fa_output_vector(current_layer);
        LAYER_apply_fa(dnn->layers[i], y2, y1);
        if(verbose) {
            printf("  ");
            for(j=0; j<y2->size; j++) {
                printf("%lf ", gsl_vector_get(y2, j));
            }
            printf("\n");
        }
        x0 = y2;
    }
    gsl_vector_memcpy(y, x0);
    return;
}
