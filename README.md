# deblur-as-a-service

A personal project on image deblurring, from first principles to production. It starts with
Fourier-domain filtering, moves through classical deconvolution (inverse filter, Wiener,
Richardson–Lucy, TV/HQS), then neural methods (DRUNet, Restormer, DiffPIR). The finished
methods are served as microservices (a Streamlit frontend, a FastAPI gateway, and CPU and
neural workers) on Kubernetes.

## Roadmap

- [ ] Phase 1: Fourier basics & low/high-pass filtering
- [ ] Phase 2: Classical deblurring
- [ ] Phase 3: Neural deblurring (DRUNet, Restormer, DiffPIR)
- [ ] Phase 4: Docker images & docker-compose
- [ ] Phase 5: Kubernetes (kind) with HPA
- [ ] Phase 6: Benchmarks & AWS demo

## Setup

Requires Python 3.11.

```bash
# create and activate the virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# register the venv as a Jupyter kernel (optional)
python -m ipykernel install --user --name deblur --display-name "deblur (.venv)"

# run tests
pytest
```
