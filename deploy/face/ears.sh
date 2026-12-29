#!/bin/sh
# What the page hears with, into the folder `ears` of a site: ears.sh /srv
#
# Moonshine tiny (Useful Sensors, MIT) as ONNX, transformers.js (Hugging Face,
# Apache-2.0) and ONNX Runtime for the browser (Microsoft, MIT). All of them are
# unmodified and pinned by SHA-256. Without this folder the page has no ears and
# offers none.
set -eu
mkdir -p "$1/ears/onnx"
cd "$1/ears"
from() { curl -fsSL --retry 3 -o "$1" "$2"; }
model=https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95
for file in config.json generation_config.json preprocessor_config.json tokenizer.json tokenizer_config.json \
    onnx/encoder_model_quantized.onnx onnx/decoder_model_merged_quantized.onnx; do
    from "$file" "$model/$file"
done
packed=$(mktemp)
from "$packed" https://registry.npmjs.org/@huggingface/transformers/-/transformers-4.4.0.tgz
tar -xzf "$packed" --strip-components=2 package/dist/transformers.min.js
from "$packed" https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz
tar -xzf "$packed" --strip-components=2 package/dist/ort-wasm-simd-threaded.asyncify.mjs package/dist/ort-wasm-simd-threaded.asyncify.wasm
sha256sum -c - <<'SUMS'
558e1e02069137c796ace1e50c48d8fe451f04a295929138e6bea885517f0edb  config.json
f9b3f711b57be7def2e50a8942f64f36ee0a55fad5b84ff93a687b6c5bcc1d44  generation_config.json
fa43a7017ef85cd1d0fba0d9aae77c8adb16990ae6f11115631f41ec5d8aa679  preprocessor_config.json
7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f  tokenizer.json
edaee394565d428ea98a663ae7209cdcfeefc5585c42d7a570ff7c986df2cd15  tokenizer_config.json
c6fc4b7bc5af75c0591fd157a1f3829b533d18e9769a888fd95a62e470dd4f4a  onnx/encoder_model_quantized.onnx
eed87831c3a6103534aae7d47a5d485025c659a1323901513961c39fe8a1a367  onnx/decoder_model_merged_quantized.onnx
18d9d80795bc14f6ff6e31809c83213a3b851d61b59a259ffa4e1de835729f56  transformers.min.js
59cf781530e1a16df2a291d78798e3ec1152467edaec402d6f9599d85047c302  ort-wasm-simd-threaded.asyncify.mjs
ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec  ort-wasm-simd-threaded.asyncify.wasm
SUMS
gzip -9 -k ./*.js ./*.mjs ./*.wasm tokenizer.json
chmod -R a+rX .
