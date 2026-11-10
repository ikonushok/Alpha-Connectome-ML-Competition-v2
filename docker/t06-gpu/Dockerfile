FROM rapidsai/base:26.10-cuda12-py3.12@sha256:a2f110d265b6cd0031ec75ef5892ee30bf637958030ccd004f40bf0a5fe0aa39

ARG LIGHTGBM_BUILD=4.7.0=cuda129_h9d201d2_8

RUN CONDA_OVERRIDE_CUDA=12.9 \
    mamba install --yes --name base --channel conda-forge --channel nodefaults \
        --freeze-installed "lightgbm=${LIGHTGBM_BUILD}" \
    && mamba clean --all --yes

LABEL org.opencontainers.image.title="Alpha Connectome T06 GPU runtime" \
      org.opencontainers.image.description="Pinned LightGBM CUDA training and nvForest GPU inference runtime" \
      alpha-connectome.lightgbm="4.7.0=cuda129_h9d201d2_8" \
      alpha-connectome.rapids="26.10" \
      alpha-connectome.cuda="12.9"
