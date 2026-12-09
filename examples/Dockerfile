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
# Bundle verified Armiger Foundry Gen-5 (v5.0.0) + backward-compatible Ultra model files at build time; checksum verification never executes downloaded code.
ADD --chmod=0444 --checksum=sha256:e9a0c98f313cee601e7b646bf7061eccb1c9d9bc3d3056a8c5a2af2eb1102bc0 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/config.json /models/config.json
ADD --chmod=0444 --checksum=sha256:353bffcd4e8de78eb6aeb098a7f0fc11e5f674358cb2df25de8fd07f6901cef7 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/vocab.json /models/vocab.json
ADD --chmod=0444 --checksum=sha256:c311b6b95db96a0c7166b93e5a2119f90c92c9d420e565747b01dfb991123978 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/calibration.json /models/calibration.json
ADD --chmod=0444 --checksum=sha256:f67bf4fd05a4288733820163a93ee4cd4629defd7c6ceeabd7f0bc8ded9c4e93 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_ultra.fp32.onnx /models/armiger_ultra.fp32.onnx
ADD --chmod=0444 --checksum=sha256:4e4c7a2dd59fb91a234e6627e7ade35062f99268d3f05370432bb9f2a2f9b1c9 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/swarm_adapter.pt /models/swarm_adapter.pt
ADD --chmod=0444 --checksum=sha256:8a8b7a4ba97cb22c3aa1f75ab33762052deb09580df464b1eabfe622a2837d26 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/validated_zero_cue_catalog.json /models/validated_zero_cue_catalog.json
ADD --chmod=0444 --checksum=sha256:4cc53fc8b40ad04dbe56c56012cb8b9a75f5b7970a408fbfa62d6a72f257997a https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/anidb_hash_v45.bin /models/anidb_hash_v45.bin
ADD --chmod=0444 --checksum=sha256:e9a136737ffe7c49b212c3d89cbee4d76f26d3ee4f8290ddb45460a30cb74f42 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_audio_meta_gen4.onnx /models/armiger_audio_meta_gen4.onnx
ADD --chmod=0444 --checksum=sha256:8e3b4463df12bfb3a846d077f3dc765730dbd4132f2238d5d6fe435aadef3097 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_audio_p_gen4.int8.onnx /models/armiger_audio_p_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:33baa831387d9e9f0cb77756fcc24d9149c3c9daf765b6d3c7bfe322d19ae15a https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_core_tier0_gen4.int8.onnx /models/armiger_core_tier0_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:6a0b1d558091942538a7d506db642d629dacb1b8063130503b3a04e1ba57ee81 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_core_tier1_gen4.int8.onnx /models/armiger_core_tier1_gen4.int8.onnx
ADD --chmod=0444 --checksum=sha256:79a56a26df60a616182312102f579fc0571f1994afd678b814f63d3b06741bcb https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_meta_refiner_gen4.onnx /models/armiger_meta_refiner_gen4.onnx
ADD --chmod=0444 --checksum=sha256:7866773db72a96254cfd063bc0828a02e0aae11e621c8f76d0bfc0d53bb273fe https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/armiger_stage25_specialist_gen5.int8.onnx /models/armiger_stage25_specialist_gen5.int8.onnx
ADD --chmod=0444 --checksum=sha256:c5c4390258be94c826e3f2c6825d7f80f27522b3672cc694bcd3940d04299408 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/audio_px_centroids_rc2.npz /models/audio_px_centroids_rc2.npz
ADD --chmod=0444 --checksum=sha256:ea3eae586bb0342bbd173cc6c54305fa96fd7c8d5aef92a7cea4608fa9bb1de5 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/gen4_runtime_config.json /models/gen4_runtime_config.json
ADD --chmod=0444 --checksum=sha256:cf968dcd57ea6977295286e47bdebbea21e7dafa3a148ddcedc56c4895125362 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/grab_outcome_priors_v5.json /models/grab_outcome_priors_v5.json
ADD --chmod=0444 --checksum=sha256:70788ac4bba99b806e59534e24c2ec6cd75c9e51c35dca9d22398b56fb826e3c https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/policy2_rider_v3.onnx /models/policy2_rider_v3.onnx
ADD --chmod=0444 --checksum=sha256:7bc57df21b4a6478dd405e56c333a68904d5ae0b8016bcaa5eb8a09531756105 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/potion_centroids_gen4.npz /models/potion_centroids_gen4.npz
ADD --chmod=0444 --checksum=sha256:4b9cd18bc25c96cd71a768120c896269c68bb2754e27726b0cb855fc17206946 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/potion_gen4_int8.pidx /models/potion_gen4_int8.pidx
ADD --chmod=0444 --checksum=sha256:0c1b185d70a12176c00364b530a0bee1bdb5fd07e4f96af4e8d68c27a81ef243 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/safety_lex_local_v6.npz /models/safety_lex_local_v6.npz
ADD --chmod=0444 --checksum=sha256:d0c0fe8e58880869914fc36c2c40e0514eb6bbc1091fb8ff88d1249246bba6b3 https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/safety_potion_qwen_proj_v6.npz /models/safety_potion_qwen_proj_v6.npz
ADD --chmod=0444 --checksum=sha256:a480c3b5fb7bb5db724fa1ce3b3c736163d7683a5bb273fe2adfcbbce95930cd https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/safety_tier2_v6_local.onnx /models/safety_tier2_v6_local.onnx
ADD --chmod=0444 --checksum=sha256:520dbf4c7400cb0852c40e821c601cb961c1d38f50d167f172ba69367398712c https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/slex_audio_px_v45.npz /models/slex_audio_px_v45.npz
ADD --chmod=0444 --checksum=sha256:516877b1bc32582ead6d88555a4f8096f23ba3d0f46b73547dbf84f439ed13ca https://huggingface.co/NorviTech/armiger-ultra/resolve/a77e9499e88928868a671611e5bb818b77c510cb/slex_core_rc2.npz /models/slex_core_rc2.npz
# Remote ADD applies --chmod to newly created parent directories too. Keep
# directories searchable while the downloaded scripts and model files stay 0444.
RUN chmod 0755 /opt/connectors /opt/connectors/bitmagnet /opt/connectors/rats-search /models \
    && python -m armiger download --directory /models --variant ultra --offline \
    && chown -R armiger:armiger /app
USER 10001:10001
ENV ARMIGER_MODEL_DIR=/models ARMIGER_CORE_RS_LIB=/usr/local/lib/libarmiger_core_rs.so ARMIGER_ENGINE=foundry ARMIGER_VARIANT=ultra ARMIGER_AUTO_DOWNLOAD=true PYTHONUNBUFFERED=1
# Fail the image build if its runtime user cannot read either connector, model, or Foundry Gen-5 Rust engine.
RUN python -c "from pathlib import Path; from armiger import ArmigerUltraPipeline; from armiger.artifacts import download_model; \
    [compile(Path(p).read_bytes(), p, 'exec') for p in \
    ('/opt/connectors/bitmagnet/bitmagnet_connector.py', '/opt/connectors/rats-search/rats_search_connector.py')]; \
    d = download_model(variant='ultra', offline=True); \
    p = ArmigerUltraPipeline.from_directory(d, offline=True, opt_in_sharing=False); \
    assert p.health_status()['runtime_engine'] == 'foundry_gen5_v5.0.0', p.health_status(); \
    r = p.classify({'name': 'Tears.of.Steel.2012.1080p.mkv', 'size': 2400000000, 'files': [{'path': 'Tears.of.Steel.2012.mkv', 'size': 2400000000}]}); \
    assert r['category'] == 'movie', r; p.close()"
EXPOSE 8096
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8096/healthz', timeout=3).read()"]
CMD ["python", "-m", "armiger", "serve", "--host", "0.0.0.0", "--port", "8096"]
