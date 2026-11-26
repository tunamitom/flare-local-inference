# Hy4 served state (written by deploy/hy4/sync.sh)

- Launcher pin: `local/flare:rt-h4-cp8-perf-cand18` (`sha256:bd936bb36f8563f0c37158bb1c9f6a7d58be90b0c0b64fd8f90ac0b79717c266`); running container image: `local/flare:rt-h4-cp8-perf-cand18`
- Production launcher snapshot: `start-h4.sh.c18-prod-dg88z-idle-fix`
- flashinfer/b12x (branch hy4 of tunamitom/flashinfer) baked into the image: `1c28e3107`
- Files here are byte copies of the running container's /opt/h4/h4_serve.py, /opt/h4/start-h4.sh,
  ~/.h4-image-build/Dockerfile and /opt/h4/healthcheck-src.sh.
