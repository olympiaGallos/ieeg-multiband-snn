# Low-latency iEEG seizure detection with multiband SNNs

This repository provides the supplementary material pdf that accompanies the main article "Low-Latency iEEG Seizure Onset Detection with Multiband Spiking Neural Networks", accepted in IEEE JBHI journal, source data and core code.

## Getting started:

Data: The SWEC-ETHZ recordings have to be downloaded first: <http://ieeg-swez.ethz.ch/>.

`tutorial/tutorial_patient_pipeline.ipynb` runs the whole pipeline for one patient,
end to end: multiband LIF encoding, training the multiband SNN, patient-specific
evaluation, streaming (real-time) inference, and the DSR lateralization heatmaps.
Point `DATA_ROOT` in the first cell at your encoded tensors, then run top to bottom.

## Requirements:
Use Python 3.10 or 3.11. From this repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```
