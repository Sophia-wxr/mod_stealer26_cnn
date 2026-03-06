#ifndef __DNN_H__
#define __DNN_H__

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <gsl/gsl_spmatrix.h>
#include <gsl/gsl_blas.h>

// Macros

#define MAX_NR_LAYERS  16

#define EULER_NUMBER 2.71828
#define PI 3.14159265358979323846
#define A 0.044715

#define GET_NR_ROWS(M0)  (sizeof(M0) / sizeof(M0[0]))
#define GET_NR_COLS(M0)  (sizeof(M0[0]) / sizeof(M0[0][0]))

// keras/tensorflow: approximate=True
static __inline__
double gelu_v2(double x)
{
    double y = 0.5 * x * (1 + tanh(sqrt(2.0 / PI) * (x + A * pow(x,3))));
    return y;
}

// keras/tensorflow: approximate=False
static __inline__
double gelu_v1(double x)
{
    double y = 0.5 * x * (1 + erf(x / 1.4142135623730951));
    return y;
}

static __inline__
double none(double x)
{
    return x;
}

static __inline__
double relu(double x)
{
    return fmax(0, x);
}

static __inline__
double sigmoid(double x) {
    // Note: pow(EULER_NUMBER, -x)))
    // is not precise enough!
    return (1 / (1 + exp(-x)));
}

static __inline__
double silu(double x) {
    return x * sigmoid(x);
}

static __inline__
double t4nh(double x) {
    return tanh(x);
}

static __inline__
double softsign(double x) {
    return (x / (1 + fabs(x)));
}

static __inline__
double softplus(double x) {
    return log(1 + exp(x));
}

static __inline__
double mish(double x) {
    return x * tanh(softplus(x));
}

static __inline__
double selu(double x) {
    double alpha = 1.6732632423543772848170429916717;
    double scale = 1.0507009873554804934193349852946;
    if(x >= 0)
        return scale * x;
    else
        return scale * alpha * (exp(x) - 1);
}

static __inline__
double elu(double x) {
    if(x >= 0)
        return x;
    else
        return (exp(x) - 1);
}

// Objects

typedef struct __layer {
    gsl_matrix *Mi;
    gsl_vector *Bi;
    double (*f)(double x);
    // tmp variables, pre-allocated
    gsl_vector *y_aff;
    gsl_vector *y_fa;
} LAYER_T;

#define NR_PTS_ORDER123 7
typedef struct __differentials_order123 {
    gsl_vector *Xk, *EpsilonVeck;
    gsl_vector *t0,*tm1,*tm2,*tm3,*tp1,*tp2,*tp3,*res;
    gsl_vector *f[NR_PTS_ORDER123];
} DIFF_ORDER123_T;

typedef struct __dnn {
    LAYER_T *layers[MAX_NR_LAYERS];
    int nr_layers;
    // tmp variables, pre-allocated
    gsl_vector *x;
    gsl_vector *y;
    gsl_vector **Ei;
    DIFF_ORDER123_T order123_vars;
} DNN_T;

// static inlined API for the DNN

static __inline__
gsl_vector *DNN_get_input_vector(DNN_T *dnn)
{
    return dnn->x;
}

static __inline__
gsl_vector *DNN_get_output_vector(DNN_T *dnn)
{
    return dnn->y;
}

static __inline__
int DNN_get_input_dimension(DNN_T *dnn)
{
    return dnn->layers[0]->Mi->size2;
}

static __inline__
int DNN_get_output_dimension(DNN_T *dnn)
{
    return dnn->layers[dnn->nr_layers-1]->Mi->size1;
}

static __inline__
gsl_vector *DNN_get_Ei(DNN_T *dnn, int i)
{
    assert(i >= 0 && i < DNN_get_input_dimension(dnn));
    return dnn->Ei[i];
}

// static inlined API for DIFF_ORDER123_T

static __inline__
gsl_vector *DNN_diff123_get_Epsilonk(DNN_T *dnn)
{
    return dnn->order123_vars.EpsilonVeck;
}

static __inline__
gsl_vector **DNN_diff123_get_f(DNN_T *dnn)
{
    return dnn->order123_vars.f;
}

static __inline__
gsl_vector *DNN_diff123_get_Xk(DNN_T *dnn)
{
    return dnn->order123_vars.Xk;
}

static __inline__
gsl_vector *DNN_diff123_get_t0(DNN_T *dnn)
{
    return dnn->order123_vars.t0;
}

static __inline__
gsl_vector *DNN_diff123_get_tm1(DNN_T *dnn)
{
    return dnn->order123_vars.tm1;
}

static __inline__
gsl_vector *DNN_diff123_get_tm2(DNN_T *dnn)
{
    return dnn->order123_vars.tm2;
}

static __inline__
gsl_vector *DNN_diff123_get_tm3(DNN_T *dnn)
{
    return dnn->order123_vars.tm3;
}

static __inline__
gsl_vector *DNN_diff123_get_tp1(DNN_T *dnn)
{
    return dnn->order123_vars.tp1;
}

static __inline__
gsl_vector *DNN_diff123_get_tp2(DNN_T *dnn)
{
    return dnn->order123_vars.tp2;
}

static __inline__
gsl_vector *DNN_diff123_get_tp3(DNN_T *dnn)
{
    return dnn->order123_vars.tp3;
}

static __inline__
gsl_vector *DNN_diff123_get_res(DNN_T *dnn)
{
    return dnn->order123_vars.res;
}

// static inlined API for the LAYER

static __inline__
int LAYER_get_output_size(LAYER_T *layer)
{
    return layer->Mi->size1;
}

static __inline__
gsl_vector *LAYER_get_affine_output_vector(LAYER_T *layer)
{
    return layer->y_aff;
}

static __inline__
gsl_vector *LAYER_get_fa_output_vector(LAYER_T *layer)
{
    return layer->y_fa;
}

static __inline__
int LAYER_get_input_size(LAYER_T *layer)
{
    return layer->Mi->size2;
}

/* Not used currently */
#if 0
static __inline__
int DNN_get_layeri_input_size(DNN_T *dnn, int i)
{
    assert(i < dnn->nr_layers);
    return dnn->layers[i]->Mi->size2;
}

static __inline__
int DNN_get_layeri_output_size(DNN_T *dnn, int i)
{
    assert(i < dnn->nr_layers);
    return dnn->layers[i]->Mi->size1;
}
#endif

// Prototypes

double get_random_double(void);
gsl_vector *get_random_vector(int, int);
void get_random_vector2(gsl_vector *, int);

LAYER_T *LAYER_create(void *, void *, int, int, double (*f)(double));
void LAYER_delete(LAYER_T *);
void LAYER_apply_affine(LAYER_T *, gsl_vector *, gsl_vector *);
void LAYER_apply_fa(LAYER_T *, gsl_vector *, gsl_vector *);

int DNN_fast_lza_wrapper(DNN_T *, double, int, double, int, double *, int, double *, double *, double *, int, int, int);
int DNN_siever_run_wrapper(DNN_T *, int, int, double, double, int, int, int, double *, int *, int);
void DNN_F_wrapper(DNN_T *, double *, int, double *, int);
void DNN_set_activation_function(DNN_T *, int, char *);
DNN_T *DNN_create_instance(int);
DNN_T *DNN_create_instance1(void);
DNN_T *DNN_create_instance22(void);
DNN_T *DNN_create_instance23(void);
DNN_T *DNN_create_instance24(void);
DNN_T *DNN_create_instance25(void);
DNN_T *DNN_create_instance26(void);
DNN_T *DNN_create_instance27(void);
DNN_T *DNN_create_instance30(void);
DNN_T *DNN_create_instance31(void);
DNN_T *DNN_create_instance50(void);
DNN_T *DNN_create_instance51(void);
DNN_T *DNN_create_instance52(void);
DNN_T *DNN_create_instance60(void);
DNN_T *DNN_create_instance61(void);
DNN_T *DNN_create_instance62(void);
void DNN_prepare_differentials_order123(DNN_T *);
gsl_vector *DNN_get_random_point(DNN_T *);
void DNN_delete(DNN_T *);
void DNN_F(DNN_T *, gsl_vector *, gsl_vector *, int);

void DISPLAY_vector(gsl_vector *, char *);
void DISPLAY_LAYER(LAYER_T *);
void DISPLAY_DNN(DNN_T *);

#endif /* __DNN_H__ */
