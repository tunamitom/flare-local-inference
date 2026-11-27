# Hy4 served state (written by deploy/hy4/sync.sh)

- Launcher pin: `local/flare:rt-h4-cp8-perf-cand19` (`sha256:534e7142cc86582f29c1a8edb88129ef9480c7e5607d03c0418edb09ecb3f9b5`); running container image: `local/flare:rt-h4-cp8-perf-cand19`
- Production launcher snapshot: `start-h4.sh.c18-prod-dg88z-idle-fix`
- flashinfer/b12x (branch hy4 of tunamitom/flashinfer) baked into the image: `1c28e3107`
- Files here are byte copies of the running container's /opt/h4/h4_serve.py, /opt/h4/start-h4.sh,
  ~/.h4-image-build/Dockerfile and /opt/h4/healthcheck-src.sh.
