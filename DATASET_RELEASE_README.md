# OrangeFruitNet+ Dataset

## Overview

OrangeFruitNet+ is a multi-stage orange phenotyping dataset developed for
research on automated orange detection in precision agriculture.

The dataset contains three phenological classes:

- `flower` – orange flowers
- `green orange` – immature green oranges
- `orange` – mature ripe oranges

## Dataset Organization

The dataset is organized into three subsets:

- Training: 1,390 images
- Validation: 180 images
- Testing: 180 images

**Total: 1,750 images.**

The dataset split lists and associated annotations should be used to reproduce
the experimental evaluation described in the accompanying research paper.

## Dataset Archive

Archive filename:

`orangefruitnet_plus_dataset.zip`

The complete dataset archive is hosted on Zenodo and distributed separately
from this GitHub source-code repository.

- **Zenodo record:** https://zenodo.org/records/24787450
- **Version 1.0.0 DOI:** https://doi.org/10.5281/zenodo.24787450
- **Concept DOI (all versions):** https://doi.org/10.5281/zenodo.24787449
- **Dataset version:** 1.0.0

Use the version DOI when citing this specific release. Use the concept DOI
when referring to the dataset independently of a particular version.

## Integrity Verification

The SHA-256 checksum is provided in `SHA256SUMS.txt`.

On macOS or Linux, verify the downloaded archive using:

```bash
shasum -a 256 orangefruitnet_plus_dataset.zip
q
