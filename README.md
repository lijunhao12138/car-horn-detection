# 汽车鸣笛检测课程设计（第一版）

这一版先用自动生成的演示录音检查完整流程，不需要先下载 UrbanSound8K。

演示录音包含 1 次长鸣、2 次间隔明显的短鸣和发动机怠速一样的背景声。

## 在 PyCharm 中运行

请先确认 PyCharm 使用的是项目自己的虚拟环境：

```text
D:\计算机软件综合课设\venv\Scripts\python.exe
```

在 PyCharm 中打开：

```text
File -> Settings -> Project -> Python Interpreter
```

选择上面的解释器。然后在 PyCharm 的 Terminal 中执行：

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果仍然提示缺少 `matplotlib`，先运行：

```powershell
python check_environment.py
```

第一行必须显示 `venv\Scripts\python.exe`。如果不是，说明当前运行配置实际使用了另一个 Python。除了项目解释器，还要检查 `Run -> Edit Configurations` 中 `generate_demo.py` 的 Python interpreter，确保它也指向 `venv\Scripts\python.exe`。

打开项目后，右键运行根目录下的 `generate_demo.py`。

运行成功后会生成：

- `data/demo/demo_30s.wav`：30 秒演示录音；
- `outputs/demo_waveform.png`：带红色检测区间的波形图；
- `outputs/demo_detection.csv`：检测结果表；
- `data/demo/demo_ground_truth.csv`：人工设定的正确答案。

要打开简单桌面界面，可以直接运行：

```powershell
python src/app.py
```

窗口中可以查看波形、查看每次鸣笛的时间，并选择一条鸣笛进行播放。

第一版跑通以后，再加入 UrbanSound8K 真实数据、10 组交叉验证和人工标注对比。

## 下载和校验 UrbanSound8K 子集

课程需要做“鸣笛 / 非鸣笛”二分类，因此保留四类：

- 正样本：`car_horn` 汽车鸣笛
- 负样本：`engine_idling` 发动机怠速、`siren` 警笛、`air_conditioner` 空调

四类合计 3358 个 WAV（约 2.5 GiB），并保留官方 fold1–fold10 划分。

先安装依赖：

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

下载并校验四类：

```powershell
.\venv\Scripts\python.exe .\download_urbansound8k.py --classes car_horn,engine_idling,siren,air_conditioner --tag selected --data-home .\data\urbansound8k_selected --expected-bytes 2686411078
```

`--expected-bytes` 只用于进度页估算剩余时间，不参与校验。数据保存在 `data/urbansound8k_selected`，校验报告为 `outputs/urbansound8k_selected_validation.json`。脚本会按官方元数据筛选类别，逐个核对 soundata 官方索引中的 MD5，最后用筛选后的索引交给 soundata validator 校验。

只重新校验已有子集：

```powershell
.\venv\Scripts\python.exe .\download_urbansound8k.py --validate-only --classes car_horn,engine_idling,siren,air_conditioner --tag selected --data-home .\data\urbansound8k_selected
```

只下载 `car_horn` 时使用 `--classes car_horn --data-home .\data\urbansound8k_car_horn`；确实需要完整数据集时去掉 `--classes`、`--tag` 和 `--data-home` 即可。若还要加入其他负样本，可以在 `--classes` 中用逗号继续追加。

说明：soundata 的官方下载入口在当前网络下速度很慢，且旧的 `zenodo.org/record/...` 链接会返回 403；脚本因此从 Hugging Face 镜像读取文件，但仍使用 soundata 的官方索引做完整性校验。

## 提取特征并进行 10 折验证

数据下载完成后，先生成带类别标签和官方 fold 的清单：

```powershell
.\venv\Scripts\python.exe .\src\prepare_urbansound8k.py
```

再把音频统一转成单声道 16 kHz，按 1 秒分析窗、0.5 秒步长提取 13 维 MFCC 的均值和标准差：

```powershell
.\venv\Scripts\python.exe .\src\extract_urbansound8k_features.py
```

最后使用逻辑回归和类别权重进行 fold1–fold10 交叉验证：

```powershell
.\venv\Scripts\python.exe .\src\train_urbansound8k.py
```

特征缓存、窗口索引和每折鸣笛精确率/召回率分别保存在 `outputs/urbansound8k_features.npz`、`outputs/urbansound8k_feature_windows.csv` 和 `outputs/urbansound8k_cv_metrics.csv`。标准化只在每折训练数据上拟合。

## 制作连续录音并验证鸣笛计数

默认从 fold10 选取汽车鸣笛和负样本，制作 30 秒合成连续录音；模型只使用 fold1–fold9 的特征训练，再对录音做滑动窗口检测：

```powershell
.\venv\Scripts\python.exe .\src\make_continuous_test.py
```

输出包括 `outputs/continuous_test_fold10.wav`、鸣笛素材插入区间真值 CSV、检测结果 CSV、事件级对照报告 JSON，以及排除 fold10 训练得到的模型文件。录音由 fold10 的鸣笛片段和负样本构成，鸣笛时间是制作时人工安排并记录的；这是可复现的受控混合测试，不是道路实录，不能单独证明模型对所有真实环境都有效。

对照报告会按时间区间做一对一匹配，并汇总命中、漏检、误检、重复或碎片事件、事件级精确率和召回率。它用于检查“长鸣算一次、两次短鸣分别计数”的事件流程；报告数值只对应这段受控测试录音。

如果演示时更看重时间位置，可使用 0.5 秒特征缓存和模型窗口（召回率 0.836，1 秒版本为 0.848；两者均为窗口级 10 折结果）：

```powershell
.\venv\Scripts\python.exe .\src\make_continuous_test.py `
  --features .\outputs\urbansound8k_features_0p5s.npz `
  --windows .\outputs\urbansound8k_feature_windows_0p5s.csv `
  --detections .\outputs\continuous_test_fold10_detections_0p5s.csv `
  --model .\outputs\urbansound8k_fold10_model_0p5s.joblib `
  --window-seconds 0.5 --hop-seconds 0.25
```

检测区间按分析窗中心换算到时间轴；0.5 秒版本在这段合成录音上检出的三次鸣笛起止时间与插入真值一致。该结果验证的是拼接录音上的流程，不代表真实道路录音的时间误差水平。

## 启动 Vue 演示界面

第一次使用时安装前端依赖并构建页面：

```powershell
cd frontend
npm install
npm run build
cd ..
```

启动本地服务：

```powershell
.\venv\Scripts\python.exe .\src\web_server.py
```

然后在浏览器打开 `http://127.0.0.1:8765`。点“更换录音”会打开项目录音库，可按类别、Fold 和文件名查找；默认包含 3358 段 UrbanSound8K 四类录音，以及一段合成演示录音。选中录音后会立即逐个分析 0.5 秒窗口，检测进度和鸣笛事件会逐步显示。检测完成后，点击事件行可跳转到对应位置回放，也可拖动时间轴。需要演示自己的音频时，点“上传 WAV / MP3”即可选择不超过 100 MB 的本地音频文件。MP3 由项目已有的音频解码库读取，不需要额外安装转换工具。

开发时可在第二个终端运行 `cd frontend` 后执行 `npm run dev -- --host 127.0.0.1`，开发服务器会把 `/api` 请求转发到 Python 服务。此处是选择文件后由本地模型逐窗扫描，不包含麦克风现场收音。

## 网页里的讲解视图

- **检测演示**：选择录音或上传 WAV / MP3，调节事件合并间隔，逐窗查看检测进度；检测完成后可点击事件跳转播放，并导出当前录音的 CSV 清单。
- **声音对比**：播放一段鸣笛和一段警笛样本，查看各自波形与频谱。频谱用于辅助观察音色，不代表单独依靠它分类。
- **实验结果**：展示 `urbansound8k_cv_metrics.csv` 里的 Fold1–Fold10 窗口级精确率和召回率，并说明整体误报较多。
- **数据与方法**：用通俗文字说明四类数据、官方 fold、MFCC 特征和滑动窗口检测流程，并标明受控混合测试不等于真实道路实录。

检测页默认把相邻命中窗口间隔不超过 0.65 秒的部分合成一次事件，可在 0–2 秒之间调节；每次检测会将当前设置同时交给网页服务。生成标准测试报告的命令行脚本也可通过 `--merge-gap` 指定间隔。

## 下载进度可视化

下载运行时，另开终端执行：

```powershell
.\venv\Scripts\python.exe .\visualize_urbansound8k_progress.py --watch --data-home .\data\urbansound8k_selected --classes car_horn,engine_idling,siren,air_conditioner --tag selected --expected-bytes 2686411078 --title "UrbanSound8K 四类子集下载进度"
```

然后用浏览器打开 `outputs/urbansound8k_selected_progress.html`。页面每 60 秒自动刷新一次，显示总体完成度、平均速度、预计剩余时间、按声音类别和按 fold 的进度；下载结束并完成最终校验后会自动停止刷新。只看一次当前快照时去掉 `--watch` 即可。

## Vue 页面：更换录音并同步播放检测结果

启动本地 Python 服务和 Vue 页面后，可点击“更换录音”选择不超过 100 MB 的 WAV 文件，再点“分析并载入”。服务会先用当前 fold10 模型扫描整段音频，完成后切换到新录音；播放时波形按播放头逐步显现，检测区间与右侧提示跟随播放位置更新。点击事件列表可跳转到对应鸣笛处。

上传文件保存在 `outputs/uploaded_audio/`，该目录已加入 Git 忽略规则。当前上传入口支持 WAV 和 MP3，单个文件不超过 100 MB；网页展示的是“预分析结果随播放同步提示”，不是麦克风现场收音检测。首次启动开发页面时，另开一个终端运行 `cd frontend`、`npm run dev -- --host 127.0.0.1`；Python API 服务仍需运行。
