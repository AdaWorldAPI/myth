# G5 (EXO-640): the browser Face Landmarker witness, served with its models.
#
# Build context: the repository root.
#   docker build -f deploy/face-witness/Dockerfile .
# Open /?models=/models: the page fetches the three models from this server
# and its worker checks each one against its pinned SHA-256 before use.
# Inference runs in the visitor's browser (oracle lane, EXO-630); the server
# only serves static files and receives no camera frames.

FROM rust:1-slim-bookworm AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# rust-toolchain.toml pins the compiler and the wasm32 target.
COPY rust-toolchain.toml ./
RUN rustup show active-toolchain
# The CLI must equal the wasm-bindgen version in Cargo.lock.
RUN cargo install --locked wasm-bindgen-cli --version 0.2.130
COPY . .
RUN cargo build --release -p myth_face_overlay --features lance-graph \
        --example face_landmarker_witness --target wasm32-unknown-unknown \
    && wasm-bindgen --target web --out-dir crates/myth_face_overlay/web/pkg \
        target/wasm32-unknown-unknown/release/examples/face_landmarker_witness.wasm

# MediaPipe's face_landmarker.task float16/1 (Google, Apache-2.0, unmodified),
# pinned by SHA-256 as on EXO-640; the three models are extracted from it.
FROM debian:bookworm-slim AS models
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /models
RUN curl -fsSL -o face_landmarker.task \
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    && echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task" | sha256sum -c - \
    && unzip -q face_landmarker.task face_detector.tflite face_landmarks_detector.tflite face_blendshapes.tflite \
    && printf '%s\n' \
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f  face_detector.tflite" \
        "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5  face_landmarks_detector.tflite" \
        "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082  face_blendshapes.tflite" \
        | sha256sum -c - \
    && rm face_landmarker.task

FROM python:3.12-slim-bookworm
WORKDIR /srv
COPY --from=build /src/crates/myth_face_overlay/web/ ./
COPY --from=models /models/ ./models/
COPY deploy/face-witness/NOTICE ./models/NOTICE
COPY deploy/face-witness/serve.py /serve.py
ENV PORT=8080
EXPOSE 8080
CMD ["python", "/serve.py"]
