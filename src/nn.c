#include "nn.h"

NN nn_make(u64 layers_len, u64 *layer_lens) {
  NN nn = {
    .len = layers_len,
    .layers = malloc(layers_len * sizeof(*nn.layers)),
  };

  for (u32 i = 0; i < layers_len; ++i) {
    nn.layers[i] = (NNLayer) {
      .len = layer_lens[i],
      .weights = malloc(layer_lens[i] * sizeof(*nn.layers[i].weights)),
    };

    for (u32 j = 0; j < layer_lens[i]; ++j)
      nn.layers[i].weights[j] = (f32) rand() / RAND_MAX * 2.0 - 1.0;
  }

  return nn;
}

void nn_delete(NN *nn) {
  for (u32 i = 0; i < nn->len; ++i)
    free(nn->layers[i].weights);
  free(nn->layers);
}
