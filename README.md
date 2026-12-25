# 如何构建一个大模型？

> “那就拆开我吧。我们从零开始，再造一个我。”

![光点从四面八方汇入模型，摄像机逐渐拉远](docs/stream.jpg)

一部没有旁白的中文科普动画。开场，鼠标在 Codex 里按下发送。镜头跟着一句回答，穿过 Transformer、训练数据和数据中心，最后回到提出问题的人。

**Fries-Cat × Codex** · 02:50.40 · 1920 × 1080 · 60 fps · 10,224 帧

这里公开的是动画渲染程序和制作笔记。运行程序会生成画面，无需模型权重、API 密钥或 GPU。片中展示的模型、对话和计算过程均为教学演示。

## 从一帧开始

建议用 Python 3.12。在仓库根目录打开终端，先准备 [Noto Sans SC 可变字体](https://fonts.google.com/noto/specimen/Noto+Sans+SC)。Windows 默认检查 `C:/Windows/Fonts/NotoSansSC-VF.ttf`。其他位置请将环境变量 `LLM_FONT` 指向字体文件。

```bash
python -m pip install -r requirements.txt
python render.py --still 86.76
python render.py --start 40.92 --end 41.88
```

打开 `out/` 就能看到一张俯视图和一段光点往返的短片。整片渲染耗时较长，建议先选喜欢的镜头试跑。可用 `-o` 指定新文件名。

```bash
python render.py -o out/full.mp4
python tests/smoke.py
```

默认静音。自备有使用权限、从零秒起至少 170.4 秒的音轨后，可加 `--audio "assets/music.mp3"`。截取短片也要提供完整音轨。音乐会影响光点和镜头运动幅度，剪辑时间仍按原片固定。详见[本地素材与授权说明](docs/making-of.md#本地素材)。

## 跟着一句回答走

| 时间 | 画面 | 从哪里读代码 |
| --- | --- | --- |
| 00:00 | 选择模型，输入提问，在第九秒发送 | [界面与转场](src/astra.py) |
| 00:25 | 拆分 token，结合上下文，预测下一个 token | [光点往返](src/astra_inside_v2.py) |
| 00:56 | 同一个开头，随着训练推进，续写逐渐成句 | [训练检查点](src/astra_learn.py) |
| 01:19 | 镜头拉远，数据源融入方块组成的互联网 | [数据汇入](src/astra_training_v3.py) |
| 01:27 | 从带伞到设置提醒，用一个雨天串起五个示例 | [模型规模与论文](docs/models.md) |
| 01:42 | 从一次参数更新到监督微调、DPO 和 RLHF | [训练与偏好](src/astra_parallel.py) |
| 01:57 | 从芯片到机柜，再到整座数据中心 | [硬件镜头](src/astra_story_machines.py) |
| 02:13 | 光点跨越地球，落在每个人的对话窗口 | [地球](src/astra_orbit.py) · [片尾](src/astra_many.py) |

| 一次预测 | 一个雨天 |
| --- | --- |
| ![预测下一个 token](docs/signal.jpg) | ![从上学时间倒推出门时间](docs/scale.jpg) |
| **同一组偏好的两种用法** | **从一块芯片拉远至整座机房** |
| ![DPO 和基于奖励模型的 RLHF](docs/preference.jpg) | ![机房俯视](docs/cloud.jpg) |

[制作笔记](docs/making-of.md)记录了为什么要把相邻的两个音合成一次运动，以及为什么最后放弃了四格分镜。改剪辑从 [src/film.py](src/film.py) 的 `SHOTS` 开始。

## 许可

© 2026 Fries-Cat。原创源码和文档采用 [MIT + NO CLAUDE 1.0](LICENSE)（`LicenseRef-MITNC-1.0`），属于有使用限制的源码公开许可。复制、修改和再分发请保留许可规定的声明和排除条款。正式成片、配乐、商标和第三方素材另行处理。本仓库与相关产品及游戏的权利人无官方关联。
