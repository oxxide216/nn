#ifndef NN_H
#define NN_H

#include "shl/shl-defs.h"

typedef struct {
  u64  len;
  f32 *values;
  f32 *weights;
} NNLayer;

typedef struct {
  u64      len;
  NNLayer *layers;
} NN;

NN    nn_make(u64 layers_len, u64 *layer_lens);
f32  *nn_forward(NN *nn, f32 *inputs);
void  nn_delete(NN *nn);

#endif // NN_H
