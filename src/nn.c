#include "nn.h"

#define SIGMOID_A 0.1

NN nn_make(u64 layers_len, u64 *layer_lens, NNActivationFunc activate) {
  NN nn = {0};
  nn.len = layers_len;
  nn.layers = malloc(nn.len * sizeof(*nn.layers));
  nn.activate = activate;

  for (u32 i = 0; i < layers_len; ++i) {
    nn.layers[i] = (NNLayer) {0};
    nn.layers[i].len = layer_lens[i];
    if (i > 0) {
      nn.layers[i].values = malloc(nn.layers[i].len * sizeof(*nn.layers[i].values));
      nn.layers[i].len *= nn.layers[i - 1].len;
    }
    nn.layers[i].weights = malloc(nn.layers[i].len * sizeof(*nn.layers[i].weights));

    for (u32 j = 0; j < nn.layers[i].len; ++j)
      nn.layers[i].weights[j] = (f32) rand() / RAND_MAX * 2.0 - 1.0;
  }

  return nn;
}

f32 *nn_forward(NN *nn, f32 *inputs) {
  if (nn->len == 0)
    return NULL;

  for (u32 i = 0; i < nn->layers[0].len; ++i)
    nn->layers[0].values[i] = inputs[i];

  for (u32 i = 1; i < nn->len; ++i) {
    NNLayer *prev = nn->layers + i - 1;
    NNLayer *current = nn->layers + i;

    for (u32 j = 0; j < current->len; ++j) {
      current->values[j] = 0.0;
      for (u32 k = 0; k < prev->len; ++k)
        current->values[j] +=
          prev->values[k] *
          current->weights[j * prev->len + k];
      current->values[j] = nn->activate(current->values[j]);
    }
  }

  return nn->layers[nn->len - 1].weights;
}

void nn_delete(NN *nn) {
  for (u32 i = 0; i < nn->len; ++i) {
    free(nn->layers[i].values);
    free(nn->layers[i].weights);
  }
  free(nn->layers);
}

f32 nn_sigmoid(f32 value) {
  return 0.5 * (1 + value / (SIGMOID_A + value >= 0.0 ? value : -value));
}

f32 nn_relu(f32 value) {
  return value > 0.0 ? value : 0.0;
}
