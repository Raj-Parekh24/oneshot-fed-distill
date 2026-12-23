FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel@sha256:14611869895df612b7b07227d5925f30ec3cd6673bad58ce3d84ed107950e014
ENV PYTHONDONTWRITEBYTECODE=1
RUN python -c "import numpy, torch, torchvision; print(numpy.__version__, torch.__version__, torchvision.__version__)"
COPY assets/ /opt/osfd/assets/
RUN if [ ! -f /opt/osfd/assets/mobilenet_v2_backbone.npz ]; then \
      python -c "import hashlib, pathlib, tarfile, tempfile, urllib.request; \
        url = 'https://github.com/Raj-Parekh24/oneshot-fed-distill/releases/download/v0.1.0/environment_assets.tar.gz'; \
        expected = '79be24a92d486a1ea1a1d926bc5d4a454312c84d785d85b94c2a740b25c9fde1'; \
        td = pathlib.Path(tempfile.mkdtemp()); arc = td / 'environment_assets.tar.gz'; \
        h = hashlib.sha256(); \
        req = urllib.request.Request(url, headers={'User-Agent': 'osfd-docker-build/0.1.0'}); \
        with urllib.request.urlopen(req, timeout=300) as r, open(arc, 'wb') as f: \
          [f.write(c) or h.update(c) for c in iter(lambda: r.read(1 << 20), b'')]; \
        assert h.hexdigest() == expected, f'sha256 mismatch: {h.hexdigest()}'; \
        with tarfile.open(arc, 'r:gz') as tf: tf.extractall('/opt/osfd/assets'); \
        arc.unlink(); td.rmdir()"; \
    fi \
    && mv /opt/osfd/assets/osfd_models.py /opt/osfd/assets/osfd_export.py /opt/osfd/ \
    && chmod -R a-w,a+rX /opt/osfd
COPY work/ /workspace/osfd/
RUN mkdir -p /workspace/osfd/submission
WORKDIR /workspace/osfd
