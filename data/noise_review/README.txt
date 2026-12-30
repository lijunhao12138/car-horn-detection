汽车鸣笛干扰声复核包｜课程研究用途

review.csv 是选中录音的目录。按音频相对路径可找到原始 WAV，未剪辑或变速。标注页使用 16 kHz 单声道试听副本，序号与此表一致。
library.csv 是桌面项目原有 3358 条录音的逐条结果。相对路径以 data/urbansound8k_selected 为起点。带 car_horn 标签的录音仅作对照。

筛选范围
ESC50：环境声 11 类，每类选 8 条。按 Freesound 源编号去重，排除了 UrbanSound8K 中已有的编号。
UrbanSound8K_new：钻孔、风镐各 9 条，分别来自官方第 1 至 9 组。下载文件与 soundata 官方索引的校验值相符。
UrbanSound8K_local：从原始库第 1 至 9 组的双模型触发录音中按 Freesound 源编号各取 1 条。它们不是新训练数据，请勿重复追加。

判读
筛选使用项目自带的两个逻辑回归模型。MFCC 阈值 0.25，Log-Mel 阈值 0.70。0.5 秒窗，0.25 秒步长，合并间隔 0.50 秒，开启原能量过滤。未满整窗的短片不作阴性推断。
双模型表示同一录音内两个模型都至少报告 1 次，未必时间重叠。表内时间以片段开始时刻为零，括号是事件峰值得分，不是准确率。模型区间是候选，非人工真值。
原始分类标签仅描述主要声音，街道背景里可能另有车笛。复听整段后，只有确定无汽车鸣笛的片段才可作为负样本。有鸣笛、拿不准、短于检测窗均应单独处理。
第 10 组不在试听包内。模型用原数据第 1 至 9 组训练，原库筛选结果只用于排查，不能当成泛化性能。训练时应在每轮训练折内部重新筛选，隔离验证和测试来源。外部数据的分组也须独立按源划分。不要用复核过的样本直接证明性能提升。

署名与许可
UrbanSound8K — J. Salamon, C. Jacoby & J. P. Bello, A Dataset and Taxonomy for Urban Sound Research, ACM MM 2014.
https://urbansounddataset.weebly.com/urbansound8k.html
ESC-50 — K. J. Piczak, ESC: Dataset for Environmental Sound Classification, ACM MM 2015.
https://github.com/karolpiczak/ESC-50  /  https://doi.org/10.1145/2733373.2806390
仅供非商业研究及教学。ESC-50 集合许可 CC BY-NC 3.0，单条署名见 review.csv 与 ESC-50-LICENSE.txt。UrbanSound8K 采用 CC BY-NC，单条原始来源见 review.csv 中的 Freesound 链接。https://creativecommons.org/licenses/by-nc/3.0/
