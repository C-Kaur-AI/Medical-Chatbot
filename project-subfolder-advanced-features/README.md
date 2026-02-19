# Digit Neural Network Visualizer

This subfolder contains a complete handwritten digit visualizer app inspired by your reference image:

- Draw on a **28x28 pixel canvas**
- Predict digits **0-9** with a compact pretrained neural network
- Visualize two hidden layers + output layer with weighted connections
- Inspect top-3 confidence in real time

## Advanced Features Included

- Live prediction while drawing
- Undo / redo with keyboard shortcuts (`Z`, `Shift+Z`)
- Optional normalization + centering preprocessing toggle
- Heatmap overlay mode for stroke intensity
- Connection sensitivity slider for graph readability
- Animated signal flow along high-impact paths
- Export drawing to PNG
- Export/import drawing state as JSON
- Save/load/delete drawing snapshots (stored in browser localStorage)

## Run

No build step is required. Open `index.html` in any modern browser:

```bash
cd project-subfolder-advanced-features
python3 -m http.server 8080
```

Then browse to:

```text
http://localhost:8080
```

## Model Notes

The model weights are generated in:

```text
scripts/generate-model.mjs
```

This script creates synthetic digit samples, trains a small neural network, and exports the pretrained weights to:

```text
model-weights.js
```
