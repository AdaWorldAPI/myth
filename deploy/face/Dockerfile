# The face mirror as a web page: face.msgraph.de.
#
# Build context: the repository root.
#   docker build -f deploy/face/Dockerfile .
#
# Everything runs in the visitor's browser; the container hands out files and
# receives no camera pictures. It binds 0.0.0.0:$PORT (Railway sets PORT) and
# answers /health when every file the page needs is there.

FROM rust:1-slim-bookworm AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# rust-toolchain.toml pins the compiler and the wasm32 target.
COPY rust-toolchain.toml ./
RUN rustup show active-toolchain || rustup toolchain install
# Must equal the wasm-bindgen version in both Cargo.lock files.
RUN cargo install --locked wasm-bindgen-cli --version 0.2.130
COPY . .
# simd128: every browser since 2023 has it, and the readings come about 1.7 times as often.
RUN RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --locked --release -p myth_face_overlay --features lance-graph \
        --example face_landmarker_witness --target wasm32-unknown-unknown \
    && wasm-bindgen --target web --out-dir /site/pkg \
        target/wasm32-unknown-unknown/release/examples/face_landmarker_witness.wasm
# The page's own crate: the readings panel for the browser, and the server.
RUN cd deploy/face \
    && cargo build --locked --release --lib --target wasm32-unknown-unknown \
    && wasm-bindgen --target web --out-dir /site/panel \
        target/wasm32-unknown-unknown/release/face_page.wasm \
    && cargo build --locked --release --bin face_page \
    && cp target/release/face_page /usr/local/bin/face_page
RUN cp -r crates/myth_face_overlay/web/avatar crates/myth_face_overlay/web/worker.js \
        deploy/face/web/page.js deploy/face/web/chats.js deploy/face/web/page.css deploy/face/web/picture.js deploy/face/web/responder.js deploy/face/web/own.js deploy/face/web/voice.js \
        deploy/face/web/ears.js deploy/face/web/ears-tap.js deploy/face/web/ears-worker.js \
        deploy/face/web/photos /site/ \
    && find /site -type f \( -name '*.wasm' -o -name '*.js' -o -name '*.json' -o -name '*.mfa' \) -exec gzip -9 -k {} +

# MediaPipe's face_landmarker.task float16/1 (Google, Apache-2.0, unmodified),
# pinned by SHA-256 as in deploy/face-witness; the page checks each model again.
FROM debian:bookworm-slim AS models
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /models
RUN curl -fsSL -o face_landmarker.task \
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    && echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task" | sha256sum -c - \
    && unzip -q face_landmarker.task face_detector.tflite face_landmarks_detector.tflite face_blendshapes.tflite \
    && rm face_landmarker.task \
    && gzip -9 -k ./*.tflite \
    && chmod a+r ./* # in the archive only the owner may read them
COPY deploy/face/ears.sh /
RUN sh /ears.sh /site

FROM debian:bookworm-slim
RUN useradd --system --uid 10001 face
COPY --from=build /usr/local/bin/face_page /usr/local/bin/face_page
COPY --from=build /site/ /srv/
COPY --from=models /models/ /srv/models/
COPY --from=models /site/ /srv/
COPY deploy/face-witness/NOTICE /srv/models/NOTICE
USER face
EXPOSE 8080
CMD ["face_page"]
