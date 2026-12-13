"""A tiny fully convolutional encoder-decoder for Braille cells.

Input  [1, 320, 320, 1] float32 in 0..1 (grayscale / 255).
Output [1, 80, 80, 9]   float32, activations applied inside the model:
    ch 0    cell-centre heatmap, sigmoid
    ch 1..6 dot 1..6 raised probability, sigmoid
    ch 7..8 cell width / 64 and height / 64, 2 * sigmoid (always >= 0, range 0..2,
            so 0..128 input pixels; smooth gradients, unlike a ReLU that can die)

Encoder: MobileNetV2-style inverted residual blocks down to stride 32 (receptive field
well over 200 input pixels, so a 64 px cell plus its neighbours is covered).
Decoder: 2x2 stride-2 transposed convs + 1x1 projected skips (Add) back to stride 4.
Only plain TFLite builtin ops: CONV_2D, DEPTHWISE_CONV_2D, TRANSPOSE_CONV, ADD,
CONCATENATION, LOGISTIC, MUL (no dilation, so no SPACE_TO_BATCH_ND; no dynamic shapes).
"""

from __future__ import annotations

import math

import keras
from keras import layers

INPUT_SIZE = 320
OUTPUT_CHANNELS = 9
# 0.95, not the Keras default 0.99: with 0.99 the moving variance keeps ~5% of its
# initial value 1.0 after 300 steps, which wrecks inference-mode outputs of short runs.
BN_MOMENTUM = 0.95


def _conv_bn(x, filters, kernel=1, stride=1, act=True, name=None):
    x = layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False,
                      name=None if name is None else name + "_conv")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=None if name is None else name + "_bn")(x)
    if act:
        x = layers.ReLU(6.0, name=None if name is None else name + "_relu")(x)
    return x


def _inverted_residual(x, out_ch, stride=1, expand=4, dilation=1, name=None):
    in_ch = x.shape[-1]
    h = _conv_bn(x, in_ch * expand, 1, name=f"{name}_exp")
    h = layers.DepthwiseConv2D(3, strides=stride, padding="same", dilation_rate=dilation,
                               use_bias=False, name=f"{name}_dw")(h)
    h = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_dw_bn")(h)
    h = layers.ReLU(6.0, name=f"{name}_dw_relu")(h)
    h = _conv_bn(h, out_ch, 1, act=False, name=f"{name}_proj")
    if stride == 1 and in_ch == out_ch:
        h = layers.Add(name=f"{name}_add")([x, h])
    return h


def build_model(width: float = 1.0, input_size: int | None = INPUT_SIZE) -> keras.Model:
    """Builds the dot model. ``width`` scales all channel counts (1.0 ~ 350k params).

    ``input_size=None`` builds a size-agnostic model (any multiple of 32) for training on
    crops; copy its weights into ``build_model(width, 320)`` (``fixed_size_copy``) to export.
    """
    def c(n):
        return max(8, int(round(n * width / 4)) * 4)

    inp = keras.Input((input_size, input_size, 1), name="image")  # None x None when input_size is None
    # stride 2: one full 3x3 conv
    x = _conv_bn(inp, c(16), 3, stride=2, name="stem")
    # stride 4: cheap depthwise downsample + pointwise, then one inverted residual block.
    # (Full-resolution inverted residual blocks cost ~40% more CPU time for little gain.)
    x = layers.DepthwiseConv2D(3, strides=2, padding="same", use_bias=False, name="down4_dw")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name="down4_dw_bn")(x)
    x = layers.ReLU(6.0, name="down4_dw_relu")(x)
    x = _conv_bn(x, c(32), 1, name="down4_pw")
    x = _inverted_residual(x, c(32), 1, expand=3, name="b3")
    s4 = x
    # stride 8
    x = _inverted_residual(x, c(48), 2, expand=4, name="b4")
    x = _inverted_residual(x, c(48), 1, expand=4, name="b5")
    s8 = x
    # stride 16
    x = _inverted_residual(x, c(64), 2, expand=4, name="b6")
    x = _inverted_residual(x, c(64), 1, expand=4, name="b7")
    s16 = x
    # stride 32: wide context (line structure, neighbouring cells)
    x = _inverted_residual(x, c(96), 2, expand=4, name="b8")
    x = _inverted_residual(x, c(96), 1, expand=4, name="b9")

    def up_merge(x, skip, ch, name):
        # Learned 2x upsampling (TRANSPOSE_CONV). Keras 3 UpSampling2D lowers to
        # SHAPE/TILE/RESHAPE ops in TFLite, which GPU delegates handle poorly.
        x = layers.Conv2DTranspose(ch, 2, strides=2, padding="same", use_bias=False, name=f"{name}_up")(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_up_bn")(x)
        x = layers.ReLU(6.0, name=f"{name}_up_relu")(x)
        s = _conv_bn(skip, ch, 1, name=f"{name}_skip")
        x = layers.Add(name=f"{name}_add")([x, s])
        return _inverted_residual(x, ch, 1, expand=3, name=f"{name}_ir")

    x = up_merge(x, s16, c(64), "u16")
    x = up_merge(x, s8, c(48), "u8")
    x = up_merge(x, s4, c(32), "u4")
    x = _inverted_residual(x, c(32), 1, expand=3, name="head_ir")

    prior = 0.05
    heat = layers.Conv2D(1, 1, activation="sigmoid", name="heat",
                         bias_initializer=keras.initializers.Constant(-math.log((1 - prior) / prior)))(x)
    dots = layers.Conv2D(6, 1, activation="sigmoid", name="dots")(x)
    # 2 * sigmoid, bias so the initial size is ~34 px (34/64/2 = 0.27).
    size = layers.Conv2D(2, 1, activation="sigmoid", name="size_sig",
                         bias_initializer=keras.initializers.Constant(math.log(0.27 / 0.73)))(x)
    size = layers.Rescaling(2.0, name="size")(size)
    out = layers.Concatenate(axis=-1, name="output")([heat, dots, size])
    return keras.Model(inp, out, name="braille_dots")


def fixed_size_copy(model: keras.Model, width: float = 1.0, input_size: int = INPUT_SIZE) -> keras.Model:
    """A copy of ``model`` (same weights) with a fixed [1, input_size, input_size, 1] input."""
    fixed = build_model(width, input_size)
    fixed.set_weights(model.get_weights())
    return fixed
