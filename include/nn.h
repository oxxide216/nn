#ifndef NN_H
#define NN_H

#include "shl/shl-defs.h"

typedef f32 (*NNActivationFunc)(f32 value);

typedef struct {
  u64  values_len;
  u64  weights_len;
  f32 *values;
  f32 *weights;
} NNLayer;

typedef struct {
  u64               len;
  NNLayer          *layers;
  NNActivationFunc  activate;
} NN;

NN    nn_make(u64 layers_len, u64 *layer_lens, NNActivationFunc activate);
f32  *nn_forward(NN *nn, f32 *inputs);
NN    nn_clone(NN *nn);
void  nn_mutate(NN *nn);
void  nn_delete(NN *nn);

f32 nn_sigmoid(f32 value);
f32 nn_relu(f32 value);

#endif // NN_H
