// Exact decoder geometry of the pinned speech tokenizer. The contract test compares
// every entry against the converter's TENSOR_INVENTORY.json, including unused input
// projections retained by canonical conversion. No tensor payload is fetched here.
export const CODEC_DECODER_SHAPES = new Map();
const shape = (name, ...dimensions) => CODEC_DECODER_SHAPES.set("decoder." + name, Object.freeze(dimensions));
const conv = (name, outputs, inputs, kernel) => {
  shape(name + ".weight", outputs, inputs, ...(kernel === undefined ? [] : [kernel]));
  shape(name + ".bias", outputs);
};

conv("decoder.0.conv", 1536, 1024, 7);
for (let block = 1; block <= 4; block++) {
  const inputs = 1536 / 2 ** (block - 1), outputs = inputs / 2;
  const prefix = `decoder.${block}.block`;
  for (const name of ["alpha", "beta"]) shape(prefix + ".0." + name, inputs);
  shape(prefix + ".1.conv.weight", inputs, outputs, [16, 10, 8, 6][block - 1]);
  shape(prefix + ".1.conv.bias", outputs);
  for (let unit = 2; unit <= 4; unit++) {
    for (const act of ["act1", "act2"]) {
      for (const name of ["alpha", "beta"]) shape(`${prefix}.${unit}.${act}.${name}`, outputs);
    }
    conv(`${prefix}.${unit}.conv1.conv`, outputs, outputs, 7);
    conv(`${prefix}.${unit}.conv2.conv`, outputs, outputs, 1);
  }
}
shape("decoder.5.alpha", 96);
shape("decoder.5.beta", 96);
conv("decoder.6.conv", 1, 96, 7);
conv("pre_conv.conv", 1024, 512, 3);
conv("pre_transformer.input_proj", 512, 1024);
conv("pre_transformer.output_proj", 1024, 512);
shape("pre_transformer.norm.weight", 512);
for (let layer = 0; layer < 8; layer++) {
  const prefix = `pre_transformer.layers.${layer}.`;
  for (const name of ["input_layernorm.weight", "post_attention_layernorm.weight",
    "mlp_layer_scale.scale", "self_attn_layer_scale.scale"]) shape(prefix + name, 512);
  for (const name of ["k_proj", "q_proj", "v_proj"]) shape(prefix + "self_attn." + name + ".weight", 1024, 512);
  shape(prefix + "self_attn.o_proj.weight", 512, 1024);
  shape(prefix + "mlp.down_proj.weight", 512, 1024);
  for (const name of ["gate_proj", "up_proj"]) shape(prefix + "mlp." + name + ".weight", 1024, 512);
}
for (const [part, layers] of [["rvq_first", 1], ["rvq_rest", 15]]) {
  const prefix = "quantizer." + part;
  shape(prefix + ".input_proj.weight", 256, 512, 1);
  shape(prefix + ".output_proj.weight", 512, 256, 1);
  for (let layer = 0; layer < layers; layer++) {
    shape(`${prefix}.vq.layers.${layer}._codebook.cluster_usage`, 2048);
    shape(`${prefix}.vq.layers.${layer}._codebook.embedding_sum`, 2048, 256);
  }
}
for (let stage = 0; stage < 2; stage++) {
  const prefix = `upsample.${stage}`;
  conv(prefix + ".0.conv", 1024, 1024, 2);
  conv(prefix + ".1.dwconv.conv", 1024, 1, 7);
  for (const name of ["gamma", "norm.bias", "norm.weight"]) shape(prefix + ".1." + name, 1024);
  conv(prefix + ".1.pwconv1", 4096, 1024);
  conv(prefix + ".1.pwconv2", 1024, 4096);
}
