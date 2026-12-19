#!/usr/bin/env bash
# Downloads the public datasets into data/. Icentia11k is fetched record by record
# inside scripts/prep_icentia2.py, so it is not downloaded here.
set -euo pipefail
mkdir -p data && cd data
wget -q -r -N -c -np -nH --cut-dirs=3 -P mitdb   https://physionet.org/files/mitdb/1.0.0/
wget -q -r -N -c -np -nH --cut-dirs=3 -P incartdb https://physionet.org/files/incartdb/1.0.0/
mkdir -p wesad
# WESAD (Schmidt et al., 2018); official download link from the dataset authors
wget -q -O wesad/WESAD.zip "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
echo "Done. FLCHAIN is loaded from scikit-survival; Icentia11k is downloaded by scripts/prep_icentia2.py."
