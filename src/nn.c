#include "nn.h"

#define SIGMOID_A 0.1

NN nn_make(u64 layers_len, u64 *layer_lens, NNActivationFunc activate) {
  NN nn = {0};
  nn.len = layers_len;
  nn.layers = malloc(nn.len * sizeof(*nn.layers));
  nn.activate = activate;

  for (u64 i = 0; i < layers_len; ++i) {
    nn.layers[i] = (NNLayer) {0};
    nn.layers[i].values_len = layer_lens[i];
    nn.layers[i].values = malloc(nn.layers[i].values_len * sizeof(*nn.layers[i].values));
    if (i > 0) {
      nn.layers[i].weights_len = nn.layers[i].values_len * nn.layers[i - 1].values_len;
      nn.layers[i].weights = malloc(nn.layers[i].weights_len * sizeof(*nn.layers[i].weights));
    }

    for (u64 j = 0; j < nn.layers[i].weights_len; ++j)
      nn.layers[i].weights[j] = (f32) rand() / RAND_MAX * 2.0 - 1.0;
  }

  return nn;
}

f32 *nn_forward(NN *nn, f32 *inputs) {
  if (nn->len == 0)
    return NULL;

  for (u64 i = 0; i < nn->layers[0].values_len; ++i)
    nn->layers[0].values[i] = inputs[i];

  for (u64 i = 1; i < nn->len; ++i) {
    NNLayer *prev = nn->layers + i - 1;
    NNLayer *current = nn->layers + i;

    for (u64 j = 0; j < current->values_len; ++j) {
      current->values[j] = 0.0;
      for (u32 k = 0; k < prev->values_len; ++k)
        current->values[j] +=
          prev->values[k] *
          current->weights[j * prev->values_len + k];
      current->values[j] = nn->activate(current->values[j]);
    }
  }

  return nn->layers[nn->len - 1].values;
}

NN nn_clone(NN *nn) {
  NN result = *nn;
  result.layers = malloc(result.len * sizeof(*result.layers));
  for (u64 i = 0; i < result.len; ++i) {
    result.layers[i] = nn->layers[i];
    NNLayer *layer = result.layers + i;
    layer->values = malloc(layer->values_len * sizeof(*layer->values));
    memcpy(layer->values, nn->layers[i].values,
           layer->values_len * sizeof(*layer->values));
    if (i > 0) {
      layer->weights =
        malloc(layer[0].weights_len * sizeof(*layer->weights));
      memcpy(layer->weights, nn->layers[i].weights,
             layer[0].weights_len * sizeof(*layer->weights));
    }
  }
  return result;
}

void nn_mutate(NN *nn) {
  if (nn->len == 0)
    return;

  u64 max = 0;
  for (u64 i = 1; i < nn->len; ++i)
    max += nn->layers[i].weights_len;

  u64 amount = rand() % (max + 1);
  for (u64 i = 0; i < amount; ++i) {
    u64 layer_index = 1 + rand() % (nn->len - 1);
    NNLayer *layer = nn->layers + layer_index;
    u64 weight_index = rand() % layer[0].weights_len;
    layer->weights[weight_index] = (f32) rand() / RAND_MAX * 2.0 - 1.0;
  }
}

void nn_delete(NN *nn) {
  for (u64 i = 0; i < nn->len; ++i) {
    free(nn->layers[i].values);
    free(nn->layers[i].weights);
  }
  free(nn->layers);
}

f32 nn_sigmoid(f32 value) {
  return 0.5 * (1 + value / (SIGMOID_A + (value >= 0.0 ? value : -value)));
}

f32 nn_relu(f32 value) {
  return value > 0.0 ? value : 0.0;
}
