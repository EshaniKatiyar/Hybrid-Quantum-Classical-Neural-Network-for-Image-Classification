# Hybrid Quantum-Classical Neural Network for Image Classification

A 16-qubit variational quantum classifier stitched to a classical output layer, trained end-to-end in PyTorch. It learns to tell two classes apart (e.g. *face* vs *hand*) from images captured live through your webcam in Google Colab — no external dataset required. The repo also includes UMAP-based tools that project the quantum feature space into interactive 3D, so you can *see* how the qubits separate the data.

Built with [PennyLane](https://pennylane.ai/) (`lightning.qubit` simulator) and PyTorch via the `qml.qnn.TorchLayer` bridge.

---

## How it works

The pipeline is deliberately small and interpretable:

1. **Capture** — Grab frames from the webcam (Colab JS bridge).
2. **Encode** — Downscale each frame to 4×4 grayscale, flatten to 16 pixels, and normalize to `[0, π]` so each pixel becomes a rotation angle.
3. **Quantum layer** — Feed the 16 angles into a 16-qubit circuit:
   - `AngleEmbedding` loads pixels onto qubits
   - `StronglyEntanglingLayers` (2 layers) entangles them to learn features
   - Measure `⟨PauliZ⟩` on each wire → a 16-dim feature vector
4. **Classical head** — A single `nn.Linear(16, 1)` + sigmoid turns the quantum features into a probability.
5. **Train** — Standard PyTorch loop: BCE loss, Adam, backprop straight through the quantum layer (parameter-shift gradients handled by PennyLane).

```
Webcam → 4×4 grayscale → angle encoding → [16-qubit circuit] → PauliZ measurements → Linear → sigmoid → class
```

## Features

- **Zero-dataset training** — collect your own 2-class dataset live (10 shots per class) straight from the webcam.
- **True hybrid model** — gradients flow through the quantum circuit and the classical layer together.
- **Live inference mode** — snap a photo and get an instant quantum score + predicted class.
- **Quantum feature visualization** — UMAP projections of the circuit's output into interactive 3D Plotly clouds, including:
  - a decision-boundary view coloring the two trained classes
  - a "quantum entropy" heatmap for rough edge detection
  - a high-density (~2,300-point) feature cloud from a single image

## Tech stack

| Layer | Tools |
|-------|-------|
| Quantum | PennyLane, `lightning.qubit` (16 qubits) |
| Classical / training | PyTorch |
| Vision | OpenCV |
| Visualization | Plotly, UMAP, Matplotlib |
| Runtime | Google Colab (webcam capture) |

## Getting started

This is written for **Google Colab**, since it relies on Colab's JavaScript webcam bridge.

1. Open the notebook in Colab (`Runtime → Run all` won't work — the capture cells wait for you).
2. Install dependencies (the first cell handles this):
   ```bash
   pip install pennylane torch torchvision plotly pandas umap-learn tqdm
   ```
   OpenCV (`cv2`) is preinstalled in Colab.
3. Run the cells in order:
   - **Setup** — builds the circuit and model.
   - **Data collection** — press Enter, capture 10 images of Class 0, then 10 of Class 1.
   - **Train** — 20 epochs, prints loss and a learning curve.
   - **Live prediction** — capture a new frame and classify it.
   - **Dashboards** *(optional)* — generate the quantum feature visualizations.

## Notes & limitations

This is a **learning / demo project**, not a production classifier — worth being upfront about:

- It's a **binary** classifier trained on ~20 self-captured images, so it overfits fast and won't generalize far beyond what you show it.
- Input is compressed to **4×4 (16 pixels)** to match the 16 qubits, so fine detail is lost by design.
- Everything runs on a **quantum simulator**, not real hardware — the point is to demonstrate the hybrid architecture, not achieve quantum advantage.
- The dense-cloud visualizations use a **fixed-weight** circuit (they map the quantum feature space, they don't classify).

## Possible extensions

- Amplitude encoding to pack more pixels into fewer qubits
- Multi-class classification with a wider classical head
- Swap the Colab webcam bridge for a static image dataset (MNIST subset, etc.) to run outside Colab
- Compare against a same-size purely classical baseline to isolate what the quantum layer contributes

## License

MIT License
