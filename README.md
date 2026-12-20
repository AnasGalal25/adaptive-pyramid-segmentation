# Multi-level image segmentation with an adaptive pyramid

Segments color images by building an adaptive pyramid: the image content, not a fixed grid,
decides which cells survive to the next level. Based on Jolion and Montanvert (1992) and
extended from grayscale to color. Written in Python with OpenCV and NumPy.

This is the code from my bachelor thesis at the German University in Cairo (June 2026),
supervised by Prof. Dr. Rimon Elias.

![Original image, color groups, simplified colors and region boundaries](examples/result.png)

## Run it

```sh
pip install -r requirements.txt
python segmentation.py examples/coffee.png
```

Each figure opens in its own window; close it to see the next one.

| Option | Default | Meaning |
|---|---|---|
| `--min-contrast` | 10 | lowest contrast that counts as a boundary |
| `--min-region-size` | 15 | at or below this size, the threshold rises |
| `--alpha` | 0.05 | how fast the threshold rises for small regions |
| `--work-size` | 768 | longest side in pixels while processing |
| `--color-group-dist` | 25 | how close two colors must be to share a group |
| `--min-px` | 100 | smallest region that can start a color group |

## How it works

All of it is in `segmentation.py`; start reading at `run_pyramid()`.

1. **Prepare:** resize the image and convert it to LAB, where distances are closer to how people
   see color differences than in RGB.
2. **Pick survivors** (`pick_survivors`): visit cells from lowest to highest local variance. A cell
   survives if no neighbor already has, so smooth areas are represented first. Neighbors share an
   edge (4-connectivity).
3. **Link** (`link_to_survivors`): find the neighboring survivor with the closest mean color for
   every other cell, and compare the contrast with a threshold that rises for small regions:
   - low contrast: the cell merges and counts toward the region's mean and variance
   - in between (noise): the cell merges but does not change the statistics
   - above the threshold: the cell stays a region of its own
4. **Repeat** until nothing merges or the level limit (30) is reached.
5. **Group colors** (`group_by_color`): the largest regions become seeds and the others join the
   seed they are close to. Comparing only with the seed stops chains of similar colors from
   joining unrelated regions.

## Results

Four test photos from the thesis, default options, on an Intel Core i7-1185G7 laptop with 16 GB
of RAM. The photos are not included here.

| Image | Start regions | Color groups | Time |
|---|---|---|---|
| Person and house | ~440,000 | 18 | 4.24 s |
| Speed limit sign | ~393,000 | 13 | 3.22 s |
| Bananas | ~393,000 | 13 | 3.65 s |
| Forest path | ~393,000 | 11 | 4.37 s |

Most merging happens in the first five or six levels.

## Limitations

- **Color grouping ignores position,** so separate objects with similar colors can share a group.
  The pyramid itself keeps them apart.
- **Dense texture is hard.** The forest photo still has about 18,000 regions at the end.
- **The evaluation is visual.** There is no score against a labelled dataset yet.
- **The last levels do little.** All four photos reach the 30-level limit; stopping when the region
  count settles would save time.
- **The color-coded view has 12 colors,** so with more than 12 groups two of them look the same.

## Credits

- J. M. Jolion and A. Montanvert, "The adaptive pyramid: A framework for 2D image analysis",
  CVGIP: Image Understanding, 55(3):339-348, 1992.
- `examples/coffee.png`: photo by Rachel Michetti, CC0, from scikit-image.
