# Anatomy Portal

Anatomy Portal is a browser viewer for studying anatomy in CT and MRI scans.

The [demo](https://jromero158486.github.io/Anatomyportal/) opens a public CT case
from TotalSegmentator. It runs locally or as a static site on GitHub Pages.

![CT slices and organ surfaces in Anatomy Portal](assets/preview.png)

*Case s1233 from TotalSegmentator, with contours and surfaces from its reference masks.*

## What it does

The slice views and 3D surfaces share the same coordinates. Selecting an organ
centres the slices on it, so its shape can be examined in the scan. The quiz asks
you to identify structures using the reference masks.

Annotations are drawn on a separate mask. After drawing on a few slices, you can
estimate the region between them and download the result as a `.nii.gz` file.
The exported mask keeps the original scan's geometry.

You can also open your own NIfTI scan. The file stays in the browser, which loads
the whole volume into memory. DICOM series and 4D volumes are unsupported.
The viewer has not been validated for clinical diagnosis.

## Tech stack

The interface uses React and TypeScript. Cornerstone3D handles the image slices
and annotation tools; vtk.js displays the organ surfaces. WebGPU is used for live
meshes and volume rendering when the browser supports it.

The Python backend uses FastAPI. Image processing relies on nibabel, SimpleITK
and VTK, with optional TotalSegmentator and MONAI models. The
[Python configuration](pyproject.toml) and [frontend package file](web/package.json)
record the dependencies.

## Data

The demo uses case `s1233` from the
[TotalSegmentator small dataset, version 2.0.1](https://zenodo.org/records/10047263),
under CC BY 4.0. The prepared case contains 22 anatomical structures on a 2 mm grid.
Its reference masks were generated with TotalSegmentator, so comparisons measure
agreement with model output.

The first run downloads about 27 MB and caches the data in `var/demo-data/`.
Later runs check file hashes and reuse it. A copy of the processed case, with
attribution, is saved under `var/demo-data/packages/`. No model weights or API key
are needed for the demo.

Data is excluded from Git. Sources and redistribution settings for the other
datasets are recorded in [configs/datasets.yaml](configs/datasets.yaml).

## Run locally

Install Python 3.11 or newer and Node.js 22 or newer. From the repository root:

```sh
python demo.py
```

The first run needs an internet connection to install dependencies and prepare
the case. The launcher installs uv and a separate Python 3.11 environment when
needed. The viewer opens at <http://127.0.0.1:8765/>.

Use `python3` if that is your Python command. Add `--no-open` to keep the browser
closed or `--port 9000` to change the port. Stop the server with Ctrl+C.

## GitHub Pages

Push the directory containing `demo.py` as the repository root. In
**Settings > Pages**, choose **GitHub Actions**. The
[Pages workflow](.github/workflows/pages.yml) publishes the demo on pushes to
`main` or manual runs.

Visitors can draw and download masks in their own browser session. Annotations
are not shared or saved to GitHub. Model inference and saving to the server
require the Python backend.

To build the same site locally:

```sh
python demo.py --build-only --base /Anatomyportal/
```

Use your repository name in the base path, or `/` for a site at the domain root.
Serve `var/site/` over HTTP. Dataset credits are included in `NOTICE.txt`.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) on PATH.
The Python package supports Python 3.11 and 3.12.

```sh
uv sync --frozen --group dev
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
cd web
npm ci
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run e2e
npm run e2e:static
```

Browser tests use synthetic data by default. `AP_DATA` and `AP_CASE` select
processed cases. Run `uv run anatomy-portal --help` for the CLI commands.

## Licence

Code: MIT; see [LICENSE](LICENSE). Data and model weights retain their own licences.

TotalSegmentator data: Wasserthal J. et al., *TotalSegmentator: Robust Segmentation
of 104 Anatomic Structures in CT Images*, Radiology: Artificial Intelligence 2023,
[doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024).

Visible Human images, when used, are **Courtesy of the U.S. National Library of
Medicine**. NLM does not endorse this project. Derived exports may not reflect
the most current source data.
