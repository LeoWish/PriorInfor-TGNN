# new_data - Raw Metaproteomics Data for 6 Samples (ABCD and ABDE)

This folder documents the download and reassembly of six Thermo mass spectrometry
`.raw` files (three biological replicates per group, 19.40 GB in total).

## Why Are the Files Split?

GitHub enforces strict per-file size limits: 100 MiB for regular Git commits,
2 GB for Git LFS (Free/Pro), and 2 GiB for Release assets. Each `.raw` file is
about 3.2 GB (~3.0 GiB), which exceeds all of these limits. Therefore each `.raw`
file was split losslessly into 2 binary parts and uploaded as assets of the
[GitHub Release `new_data_6samples`](https://github.com/LeoWish/PriorInfor-TGNN/releases/tag/new_data_6samples).
Releases have no limit on total size or bandwidth. This folder contains the
manifest, MD5 checksums, and a reassembly script.

## Samples and Split Parts

| Group | Sample ID | Restored File | Size (bytes) | MD5 | Release Parts |
|---|---|---|---|---|---|
| ABCD | MLJ2908131 | `MLJ2908131_ABCD_end_1_1.raw` | 3,194,791,958 | `07783878cafe44f12534bd42ea0ecc43` | `new_data__MLJ2908131_ABCD_end_1_1.raw.part01`, `.part02` |
| ABCD | MLJ2908132 | `MLJ2908132_ABCD_end_2_2.raw` | 3,224,618,950 | `08fd8374fbc77315c58d2e129ce88eaf` | `new_data__MLJ2908132_ABCD_end_2_2.raw.part01`, `.part02` |
| ABCD | MLJ2908133 | `MLJ2908133_ABCD_end_3_3.raw` | 3,255,530,386 | `ea3ae0c5fe513b2786bc54a4ce5b7ab8` | `new_data__MLJ2908133_ABCD_end_3_3.raw.part01`, `.part02` |
| ABDE | MLJ2908137 | `MLJ2908137_ABDE_end_1_7.raw` | 3,185,968,014 | `1852520ef2d71c0d715902b262332e17` | `new_data__MLJ2908137_ABDE_end_1_7.raw.part01`, `.part02` |
| ABDE | MLJ2908138 | `MLJ2908138_ABDE_end_2_8.raw` | 3,214,131,600 | `29b93b17497dbeb49eec1a17e088cbc6` | `new_data__MLJ2908138_ABDE_end_2_8.raw.part01`, `.part02` |
| ABDE | MLJ2908139 | `MLJ2908139_ABDE_end_3_9.raw` | 3,321,845,240 | `8ddd0422f7aa8f208706e075ebaabbfd` | `new_data__MLJ2908139_ABDE_end_3_9.raw.part01`, `.part02` |

Search result file (not split, 183 MB):
`new_data__20261117_112425_sp_MJ20261029100_PP20261103637.sne`
(MD5 `2986d95d32044e6011bb0c80072a76a1`).
Note: this `.sne` file is the joint Spectronaut search result covering all nine
raw files (ABCD, ABCE, ABDE), while only the six ABCD and ABDE `.raw` files are
released here.

Exact part sizes and file names are listed in [`file_manifest.json`](file_manifest.json).

## Download

Option 1: GitHub CLI (recommended for large transfers)

```bash
gh release download new_data_6samples --repo LeoWish/PriorInfor-TGNN --dir ./release_parts
```

Option 2: Open the Release page in a browser and download all 13 assets into a
single folder named `release_parts`.

## Reassembly and Checksum Verification

Option 1: Use `reassemble.py` in this folder (joins parts in order and checks MD5)

```bash
python reassemble.py --parts-dir ./release_parts --out-dir ./restored_raw
```

Option 2: Windows command line, example for the first sample

```bat
copy /b release_parts\new_data__MLJ2908131_ABCD_end_1_1.raw.part01+release_parts\new_data__MLJ2908131_ABCD_end_1_1.raw.part02 restored_raw\MLJ2908131_ABCD_end_1_1.raw
certutil -hashfile restored_raw\MLJ2908131_ABCD_end_1_1.raw MD5
```

The MD5 checksums of all six restored files must match the table above. The
parts are produced by plain sequential binary splitting with no compression, so
the restored files are byte-identical to the originals.

## Notes

- The ABCE group (three `.raw` files) is not included in this dataset.
- For public archiving of mass spectrometry data, consider depositing these
  files in a ProteomeXchange partner repository (iProX or PRIDE) as well.
