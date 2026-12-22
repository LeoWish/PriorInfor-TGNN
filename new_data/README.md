# new_data — 6 个宏蛋白质组样品原始数据（ABCD / ABDE）

本目录记录 6 个 Thermo 质谱 `.raw` 原始文件（每组 3 个生物学重复，共 19.40 GB）的下载与还原方法。

## 为什么需要切分？

GitHub 对单个文件有硬性上限：普通 Git 提交 100 MiB、Git LFS（Free/Pro）2 GB、Release 附件 2 GiB。
每个 `.raw` 约 3.2 GB（≈3.0 GiB），均超出上限，因此将每个 `.raw` **无损切成 2 段**，作为
[GitHub Release `new_data_6samples`](https://github.com/LeoWish/PriorInfor-TGNN/releases/tag/new_data_6samples)
的附件上传（Release 不限制总大小与下载流量）。本目录保留清单、MD5 与合并校验脚本。

## 样品与分片清单

| 分组 | 样品编号 | 还原后文件名 | 大小 (bytes) | MD5 | Release 分片 |
|---|---|---|---|---|---|
| ABCD | MLJ2908131 | `MLJ2908131_ABCD_end_1_1.raw` | 3,194,791,958 | `07783878cafe44f12534bd42ea0ecc43` | `new_data__MLJ2908131_ABCD_end_1_1.raw.part01`, `.part02` |
| ABCD | MLJ2908132 | `MLJ2908132_ABCD_end_2_2.raw` | 3,224,618,950 | `08fd8374fbc77315c58d2e129ce88eaf` | `new_data__MLJ2908132_ABCD_end_2_2.raw.part01`, `.part02` |
| ABCD | MLJ2908133 | `MLJ2908133_ABCD_end_3_3.raw` | 3,255,530,386 | `ea3ae0c5fe513b2786bc54a4ce5b7ab8` | `new_data__MLJ2908133_ABCD_end_3_3.raw.part01`, `.part02` |
| ABDE | MLJ2908137 | `MLJ2908137_ABDE_end_1_7.raw` | 3,185,968,014 | `1852520ef2d71c0d715902b262332e17` | `new_data__MLJ2908137_ABDE_end_1_7.raw.part01`, `.part02` |
| ABDE | MLJ2908138 | `MLJ2908138_ABDE_end_2_8.raw` | 3,214,131,600 | `29b93b17497dbeb49eec1a17e088cbc6` | `new_data__MLJ2908138_ABDE_end_2_8.raw.part01`, `.part02` |
| ABDE | MLJ2908139 | `MLJ2908139_ABDE_end_3_9.raw` | 3,321,845,240 | `8ddd0422f7aa8f208706e075ebaabbfd` | `new_data__MLJ2908139_ABDE_end_3_9.raw.part01`, `.part02` |

配套搜库结果文件（未切分，183 MB）：
`new_data__20261117_112425_sp_MJ20261029100_PP20261103637.sne`（MD5 `2986d95d32044e6011bb0c80072a76a1`）。
注意：该 `.sne` 是全部 9 个样品（ABCD / ABCE / ABDE）联合检索的结果，本次仅公开其中 ABCD、ABDE 共 6 个 `.raw`。

精确的分片大小与文件名见 [`file_manifest.json`](file_manifest.json)。

## 下载

方式一：GitHub CLI（推荐，断点续传更稳）

```bash
gh release download new_data_6samples --repo LeoWish/PriorInfor-TGNN --dir ./release_parts
```

方式二：浏览器打开 Release 页面，逐个下载 13 个附件到同一文件夹 `release_parts`。

## 还原与校验

方式一：使用本目录的 `reassemble.py`（自动按序合并并校验 MD5）

```bash
python reassemble.py --parts-dir ./release_parts --out-dir ./restored_raw
```

方式二：Windows 命令行逐个合并（示例为第一个样品）

```bat
copy /b release_parts\new_data__MLJ2908131_ABCD_end_1_1.raw.part01+release_parts\new_data__MLJ2908131_ABCD_end_1_1.raw.part02 restored_raw\MLJ2908131_ABCD_end_1_1.raw
certutil -hashfile restored_raw\MLJ2908131_ABCD_end_1_1.raw MD5
```

6 个文件还原后的 MD5 应与上表完全一致。分片采用纯二进制顺序切分，未压缩，合并后字节级等价于原始文件。

## 备注

- 原始目录：`G:\宏转录新分析，宏蛋白组和宏基因组-新测数据_261125\MJ20261029100-高通量宏蛋白-旗舰版-ZX-P-261029009-9个样本\rawdata\PP20261103637`
- 本数据集不含 ABCE 组的 3 个 `.raw`。
