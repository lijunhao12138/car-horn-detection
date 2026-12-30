# 音频来源与使用范围

仓库随附的环境声仅供非商业研究和教学。请保留作者署名、来源链接及各数据集的许可。两份清单中的路径相对于项目根目录，`sha256` 对应原始 WAV 字节。选取录音时未改写音频，特征提取时在内存中转换采样率。

## ESC-50

Karol J. Piczak, [ESC: Dataset for Environmental Sound Classification](https://doi.org/10.1145/2733373.2806390), ACM Multimedia, 2015. [原数据集](https://github.com/karolpiczak/ESC-50) 整体采用 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/)。保留了 [原始许可及单段录音的署名](noise_train/esc50-license.txt)。

- [训练清单](noise_train/manifest.csv) 中的 164 条录音作为低权重背景标签。
- [复核清单](noise_review/manifest.csv) 中 `source=esc50` 的 88 条录音只用于测试。训练和复核清单的 `credit` 列列出原作者、Freesound 链接及单条授权。

## UrbanSound8K

J. Salamon, C. Jacoby and J. P. Bello, [A Dataset and Taxonomy for Urban Sound Research](https://doi.org/10.1145/2647868.2655045), ACM Multimedia, 2014. [UrbanSound8K 数据说明和许可](https://urbansounddataset.weebly.com/urbansound8k.html) 采用署名、非商业使用条款。单段音频来源可按 [清单](noise_review/manifest.csv) 的 Freesound ID 和 `credit` 链接查询。

- `source=construction` 的 18 条施工声用于干扰测试，来自第 1 至 9 折。
- `source=local` 的 47 条复核样本沿用原库路径和官方分组，计入原始四类数据，不能重复作为新增独立测试样本。
- [官方元数据](urbansound8k_selected/metadata/UrbanSound8K.csv) 保留所有分组记录，未打包的原始音频可以用项目根目录的下载脚本补齐。

`review.csv` 与 `README.txt` 记录早期筛选过程。当前仓库直接使用 `manifest.csv` 中的路径。分类和检测结果均不能替代人工逐段标注。
