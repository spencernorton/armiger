FROM rust:1.83-slim-bookworm AS rust-builder
WORKDIR /build
COPY src/armiger/rust/armiger_core_rs ./armiger_core_rs
RUN cd armiger_core_rs && cargo build --release && strip target/release/libarmiger_core_rs.so || true

FROM python:3.12-slim
WORKDIR /app
COPY --from=rust-builder --chmod=0755 /build/armiger_core_rs/target/release/libarmiger_core_rs.so /usr/local/lib/libarmiger_core_rs.so
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ".[ultra]" \
    && useradd --create-home --uid 10001 armiger
# Immutable connector source. Model downloads contain data only.
ADD --chmod=0444 --checksum=sha256:5798537d28c1644bcaa5d3f77dbc4ebdd7e9191d2dc4ad6c585bb7bb7e2d04fb https://raw.githubusercontent.com/spencernorton/Armiger-Connectors/99dcc59b8e733b4063bf09f61bcb80b73e802bd1/bitmagnet/bitmagnet_connector.py /opt/connectors/bitmagnet/bitmagnet_connector.py
ADD --chmod=0444 --checksum=sha256:1193569b699fa6b211189bd0797e4831c19c269347dc2e944f0c21455a0c80d9 https://raw.githubusercontent.com/spencernorton/Armiger-Connectors/99dcc59b8e733b4063bf09f61bcb80b73e802bd1/rats-search/rats_search_connector.py /opt/connectors/rats-search/rats_search_connector.py
# Bundle verified Armiger Foundry Gen-4 (v4.0.0) + backward-compatible Ultra model files at build time; checksum verification never executes downloaded code.
ADD --chmod=0444 --checksum=sha256:e9a0c98f313cee601e7b646bf7061eccb1c9d9bc3d3056a8c5a2af2eb1102bc0 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/config.json /models/config.json
ADD --chmod=0444 --checksum=sha256:353bffcd4e8de78eb6aeb098a7f0fc11e5f674358cb2df25de8fd07f6901cef7 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/vocab.json /models/vocab.json
ADD --chmod=0444 --checksum=sha256:c311b6b95db96a0c7166b93e5a2119f90c92c9d420e565747b01dfb991123978 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/calibration.json /models/calibration.json
ADD --chmod=0444 --checksum=sha256:f67bf4fd05a4288733820163a93ee4cd4629defd7c6ceeabd7f0bc8ded9c4e93 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_ultra.fp32.onnx /models/armiger_ultra.fp32.onnx
ADD --chmod=0444 --checksum=sha256:4e4c7a2dd59fb91a234e6627e7ade35062f99268d3f05370432bb9f2a2f9b1c9 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/swarm_adapter.pt /models/swarm_adapter.pt
ADD --chmod=0444 --checksum=sha256:8a8b7a4ba97cb22c3aa1f75ab33762052deb09580df464b1eabfe622a2837d26 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/validated_zero_cue_catalog.json /models/validated_zero_cue_catalog.json
ADD --chmod=0444 --checksum=sha256:0abf6656c4e1698535d8fe4ab74dcd0c02cdc3eb99afce6d33adde1f8f03f5f4 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_audio_meta_gen4.onnx /models/armiger_audio_meta_gen4.onnx
ADD --chmod=0444 --checksum=sha256:2d177be099ad1338663e6a85013a655e316753df813055adad28d50dc8adebef https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_audio_p_gen4.int8.onnx /models/armiger_audio_p_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:b1d160b4aefc50709657c40995b5c14327abbfb7eae6e344846f28f178cba0f3 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_core_tier0_gen4.int8.onnx /models/armiger_core_tier0_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:e96a927489e9af03c7bd3df48acbba8f5d24d7a1b849cf2c67893918987fbf6c https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_core_tier1_gen4.int8.onnx /models/armiger_core_tier1_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:4476c64a59322a37f64ce7522eaffbe958406983ab6f2c44fbe511d4cf89984c https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/armiger_meta_refiner_gen4.onnx /models/armiger_meta_refiner_gen4.onnx
ADD --chmod=0444 --checksum=sha256:e54869baafaec326b09bf2f1eec7d8605c10fd26b3d264b676001d204f7d06ec https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/audio_px_centroids_rc2.npz /models/audio_px_centroids_rc2.npz
ADD --chmod=0444 --checksum=sha256:1ad3e6a2aeb92211bbc171c1077b1db8e6dc6e88a5d8bda5eefadcb14609f8aa https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/gen4_runtime_config.json /models/gen4_runtime_config.json
ADD --chmod=0444 --checksum=sha256:70788ac4bba99b806e59534e24c2ec6cd75c9e51c35dca9d22398b56fb826e3c https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/policy2_rider_v3.onnx /models/policy2_rider_v3.onnx
ADD --chmod=0444 --checksum=sha256:2b31aaf7078a15c34b1b682b61ab1d320cbb257b636a67d0f7c792bca11760c5 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/potion_centroids_gen4.npz /models/potion_centroids_gen4.npz
ADD --chmod=0444 --checksum=sha256:4b9cd18bc25c96cd71a768120c896269c68bb2754e27726b0cb855fc17206946 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/potion_gen4_int8.pidx /models/potion_gen4_int8.pidx
ADD --chmod=0444 --checksum=sha256:0c1b185d70a12176c00364b530a0bee1bdb5fd07e4f96af4e8d68c27a81ef243 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/safety_lex_local_v6.npz /models/safety_lex_local_v6.npz
ADD --chmod=0444 --checksum=sha256:d0c0fe8e58880869914fc36c2c40e0514eb6bbc1091fb8ff88d1249246bba6b3 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/safety_potion_qwen_proj_v6.npz /models/safety_potion_qwen_proj_v6.npz
ADD --chmod=0444 --checksum=sha256:a480c3b5fb7bb5db724fa1ce3b3c736163d7683a5bb273fe2adfcbbce95930cd https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/safety_tier2_v6_local.onnx /models/safety_tier2_v6_local.onnx
ADD --chmod=0444 --checksum=sha256:c46900fb91f802b195b4ae9655f674414f261d2a9f7aaf304325222886e2ddc8 https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/slex_audio_px_rc2.npz /models/slex_audio_px_rc2.npz
ADD --chmod=0444 --checksum=sha256:0e3488035a2cc5cce0275640994528f6db0cd48b2d9233b1cfde567f44a4787a https://huggingface.co/NorviTech/armiger-ultra/resolve/a0531ea49518683193ce592c06dc4507605179d9/slex_core_rc2.npz /models/slex_core_rc2.npz
# Remote ADD applies --chmod to newly created parent directories too. Keep
# directories searchable while the downloaded scripts and model files stay 0444.
RUN chmod 0755 /opt/connectors /opt/connectors/bitmagnet /opt/connectors/rats-search /models \
    && python -m armiger download --directory /models --variant ultra --offline \
    && chown -R armiger:armiger /app
USER 10001:10001
ENV ARMIGER_MODEL_DIR=/models ARMIGER_CORE_RS_LIB=/usr/local/lib/libarmiger_core_rs.so ARMIGER_ENGINE=foundry ARMIGER_VARIANT=ultra ARMIGER_AUTO_DOWNLOAD=true PYTHONUNBUFFERED=1
# Fail the image build if its runtime user cannot read either connector, model, or Foundry Gen-4 Rust engine.
RUN python -c "from pathlib import Path; from armiger import ArmigerUltraPipeline; from armiger.artifacts import download_model; \
    [compile(Path(p).read_bytes(), p, 'exec') for p in \
    ('/opt/connectors/bitmagnet/bitmagnet_connector.py', '/opt/connectors/rats-search/rats_search_connector.py')]; \
    d = download_model(variant='ultra', offline=True); \
    p = ArmigerUltraPipeline.from_directory(d, offline=True, opt_in_sharing=False); \
    assert p.health_status()['runtime_engine'] == 'foundry_gen4_v4.0.0', p.health_status(); \
    r = p.classify({'name': 'Tears.of.Steel.2012.1080p.mkv', 'size': 2400000000, 'files': [{'path': 'Tears.of.Steel.2012.mkv', 'size': 2400000000}]}); \
    assert r['category'] == 'movie', r; p.close()"
EXPOSE 8096
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8096/healthz', timeout=3).read()"]
CMD ["python", "-m", "armiger", "serve", "--host", "0.0.0.0", "--port", "8096"]
