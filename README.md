# deblur-as-a-service

## What this project does

**Problem.** Deep restoration models, especially diffusion models, give the best deblurring
quality but are slow and expensive to run. Classical filters (Wiener, Richardson–Lucy) cost
almost nothing but fail on hard inputs. Sending every image to the most expensive model
wastes compute.

**Solution.** An adaptive deblurring service. It first estimates each input's degradation
directly from the image (noise level, blur strength), then routes the image to the cheapest
method expected to reach good quality: classical, CNN (DRUNet / Restormer), or diffusion
(DiffPIR).

**Trust map.** Diffusion models can hallucinate detail. For neural outputs, the service also
returns a confidence map from a data-consistency check (re-blur the output and compare it
with the input), highlighting regions that are likely invented.

**Headline result (to be filled in):** Adaptive routing keeps quality within X dB PSNR of
always-diffusion while using Y% less compute.

## Architecture

Diagram coming soon.

## Roadmap

- [ ] Phase 1: Fourier basics — spectra, ideal/Butterworth/Gaussian low- and high-pass filters, ringing
- [ ] Phase 2: Classical deblurring — inverse filter, Wiener, Richardson–Lucy, TV/HQS
- [ ] Phase 3: Neural deblurring — DRUNet (PnP-HQS), Restormer, DiffPIR
- [ ] Phase 4: Degradation estimator — no-reference noise σ and blur-strength estimation, validated on synthetic data
- [ ] Phase 5: Router + trust map — sweep noise × blur to learn which method is cheapest-sufficient; data-consistency confidence map for neural outputs
- [ ] Phase 6: Services — Docker images for Streamlit frontend, FastAPI gateway (with router), classical and neural workers; Redis queue; MinIO storage; docker-compose
- [ ] Phase 7: Kubernetes (kind) — separate deployments and HPA policies per worker type
- [ ] Phase 8: Evaluation — adaptive vs always-Wiener vs always-diffusion: quality, latency, compute saved; short AWS demo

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
