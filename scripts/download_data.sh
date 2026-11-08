#!/usr/bin/env bash
# KuaiRand-Pure (47 MB) from Zenodo record 10439422 -> data/KuaiRand-Pure/data/*.csv
set -euo pipefail
mkdir -p data && cd data
[ -d KuaiRand-Pure ] || { curl -L -o KuaiRand-Pure.tar.gz "https://zenodo.org/api/records/10439422/files/KuaiRand-Pure.tar.gz/content"; tar xzf KuaiRand-Pure.tar.gz; rm KuaiRand-Pure.tar.gz; }
echo "KuaiRand-Pure ready in data/KuaiRand-Pure/data"
