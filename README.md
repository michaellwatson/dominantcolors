# Palette Extraction CLI

Artist-friendly Python CLI that extracts dominant colors from images and generates palette visuals, harmony suggestions, and diagnostic reports.

## Features

- **Dominant color extraction** – KMeans clustering in CIELAB with DeltaE2000 deduplication
- **Core outputs** – Weighted bar, swatches grid, value strips, harmony board, JSON report
- **Artist extras** – Focal simulation, contrast heat map, temperature map, diagnosis card, painting simulation, and more

## Requirements

- Python 3.11+
- OpenCV, NumPy, scikit-learn, Pillow

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python palette.py <image_path> [options]
```

### Basic Examples

```bash
python palette.py photo.jpg
python palette.py art.png --k 15 --out ./my_palettes
python palette.py logo.png --max-dim 400 --dedupe-deltae 5
python palette.py art.png --extras
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--k` | 10 | Number of color clusters |
| `--top` | 5 | Top N colors for harmony suggestions |
| `--out` | ./palette_out | Output directory |
| `--seed` | — | Random seed for reproducibility |
| `--max-dim` | 600 | Max dimension for downscaling |
| `--dedupe-deltae` | 3.0 | DeltaE threshold for merging nearby colors |
| `--extras` | — | Enable all artist features |
| `--features` | — | Comma-separated list of specific features |

## Outputs

### Core (always generated)

| File | Description |
|------|-------------|
| `palette.json` | Full report: metadata, colors (hex, rgb, lab, weight, rank), harmonies |
| `palette_weighted.png` | Horizontal bar with segment widths proportional to weight |
| `swatches_grid.png` | Grid of swatches with HEX, RGB, and % |
| `value_strips.png` | Colors sorted by lightness (L*), light to dark |
| `harmony_board.png` | Harmony suggestions for top N colors |

### With `--extras` or `--features`

| File | Description |
|------|-------------|
| `focal_simulation.png` | 90/8/2% layout: dominant bg, secondary shapes, accent square |
| `contrast_heatmap.png` | N×N DeltaE matrix (dark = low contrast) |
| `temperature_map.png` | Warm/cool/neutral bar with % and suggestions |
| `saturation_ladder.png` | Colors sorted by saturation (muted → vibrant) |
| `value_compression.png` | Grayscale strip + L* histogram + highlight tip |
| `shadow_bias.png` | Before/after L*×0.85 and “holds/collapses” note |
| `complement_stress_test.png` | Base + pure, muted, saturated, value-shifted complements |
| `diagnosis_card.png` | Labels, suggestions, material support, “what palette wants” |
| `harmony_wheel.png` | Color wheel with palette dots and complement lines |
| `painting_simulation.png` | Abstract composition using palette colors |
| `accent_strength_test.png` | Base + sat boost, value boost, darker variants |
| `cinematic_lighting.png` | Warm/cool/neutral lighting swatches |
| `limited_palette.png` | 3/5/2 color composition previews |
| `composition_weight_map.png` | Radial layout: size=weight, distance=saturation, angle=hue |
| `gold_ratio.png` | 60/30/10 or 70/20/10 suggested breakdown |

### Selective features

```bash
python palette.py art.png --features focal,heatmap,temperature,diagnosis
```

Available feature names: `focal`, `heatmap`, `temperature`, `diagnosis`, `value_compression`, `harmony_wheel`, `painting`, `accent_test`, `cinematic`, `material`, `limited_palette`, `weight_map`, `gold_ratio`, `complement_stress`, `saturation_ladder`, `shadow_bias`, `dna`, `wants`

## JSON Schema

`palette.json` includes:

- `input` – filename, dimensions, k requested, k final
- `colors` – hex, rgb, lab, weight, rank for each color
- `harmonies` – per-color harmony hex lists

With `--extras`:

- `temperature` – warm_pct, cool_pct, neutral_pct
- `palette_dna` – hue_spread, value_spread, saturation_dominant, contrast, temperature_bias, mood
- `material_support` – suggested scene types (Earth, Western, Portrait, etc.)
- `palette_wants` – short text description

## Transparency

Transparent PNGs are supported: fully transparent pixels are ignored during extraction.

## License

See [LICENSE](LICENSE).
